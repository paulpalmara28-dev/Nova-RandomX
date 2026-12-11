use crate::randomx::light_dataset::LightDatasetV1;

pub const DATASET_BASE_SIZE: usize = 2_147_483_648;
pub const DATASET_EXTRA_SIZE: usize = 33_554_368;
pub const DATASET_ITEM_SIZE: usize = 64;
pub const DATASET_TOTAL_SIZE: usize = DATASET_BASE_SIZE + DATASET_EXTRA_SIZE;
pub const DATASET_TOTAL_ITEMS: usize = DATASET_TOTAL_SIZE / DATASET_ITEM_SIZE;

pub struct FullDatasetV1 {
    lines: Vec<[u64; 8]>,
    word_offset: usize,
    logical_count: usize,
    aligned_storage: bool,
}

fn reserve_lines(count: usize) -> Result<Vec<[u64; 8]>, std::collections::TryReserveError> {
    let mut lines = Vec::new();
    lines.try_reserve_exact(count)?;
    Ok(lines)
}
fn alignment_requested() -> Result<bool, String> {
    alignment_setting(std::env::var("DEEPHASH_DATASET_ALIGN64"))
}

fn alignment_setting(value: Result<String, std::env::VarError>) -> Result<bool, String> {
    match value {
        Err(std::env::VarError::NotPresent) => Ok(true),
        Ok(v) if v == "0" => Ok(false),
        Ok(v) if v == "1" => Ok(true),
        Ok(v) => Err(format!("DEEPHASH_DATASET_ALIGN64 debe ser 0 o 1, no {v}")),
        Err(e) => Err(e.to_string()),
    }
}

fn huge_pages_requested() -> Result<bool, String> {
    match std::env::var("DEEPHASH_HUGEPAGES") {
        Err(std::env::VarError::NotPresent) => Ok(false),
        Ok(value) if value == "0" => Ok(false),
        Ok(value) if value == "1" => Ok(true),
        Ok(value) => Err(format!("DEEPHASH_HUGEPAGES debe ser 0 o 1, no {value}")),
        Err(error) => Err(format!("No se pudo leer DEEPHASH_HUGEPAGES: {error}")),
    }
}

#[cfg(target_os = "linux")]
fn advise_huge_pages<T>(allocation: &mut Vec<T>, count: usize) -> Result<(), String> {
    let byte_len = count
        .checked_mul(std::mem::size_of::<T>())
        .ok_or("Tamaño del dataset fuera de rango")?;
    let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    let page_size = usize::try_from(page_size)
        .map_err(|error| format!("Tamaño de página inválido: {error}"))?;

    if page_size == 0 || !page_size.is_power_of_two() {
        return Err(format!("Tamaño de página no soportado: {page_size}"));
    }

    let address = allocation.as_mut_ptr().cast::<u8>();
    let address_value = address as usize;
    let offset = (page_size - address_value % page_size) % page_size;
    let advised_len = byte_len.saturating_sub(offset) & !(page_size - 1);
    if advised_len == 0 {
        return Err("El dataset no contiene páginas completas para MADV_HUGEPAGE".into());
    }

    let advised_address = unsafe { address.add(offset) };
    let result = unsafe { libc::madvise(advised_address.cast(), advised_len, libc::MADV_HUGEPAGE) };
    if result != 0 {
        return Err(format!(
            "MADV_HUGEPAGE falló: {}",
            std::io::Error::last_os_error()
        ));
    }
    Ok(())
}

#[cfg(not(target_os = "linux"))]
fn advise_huge_pages<T>(_: &mut Vec<T>, _: usize) -> Result<(), String> {
    Err("DEEPHASH_HUGEPAGES solo está disponible en Linux".into())
}

impl FullDatasetV1 {
    pub fn generate_prefix(light: &LightDatasetV1, count: usize) -> Result<Self, String> {
        if count > DATASET_TOTAL_ITEMS {
            return Err("Cantidad superior al dataset RandomX V1".into());
        }

        let mut lines = Vec::new();
        lines
            .try_reserve_exact(count)
            .map_err(|e| format!("No se pudo reservar memoria: {e}"))?;

        for index in 0..count {
            let address = (index as u64) * DATASET_ITEM_SIZE as u64;
            lines.push(light.read_line(address)?);
        }

        Ok(Self {
            lines,
            word_offset: 0,
            logical_count: count,
            aligned_storage: false,
        })
    }

    pub fn generate_prefix_parallel(
        light: &LightDatasetV1,
        count: usize,
        threads: usize,
    ) -> Result<Self, String> {
        Self::generate_parallel(count, threads, |address| light.read_line(address))
    }

    pub(crate) fn generate_parallel(
        count: usize,
        threads: usize,
        read_line: impl Fn(u64) -> Result<[u64; 8], String> + Sync,
    ) -> Result<Self, String> {
        Self::generate_parallel_selected(
            count,
            threads,
            read_line,
            alignment_requested()?,
            reserve_lines,
        )
    }

    pub(crate) fn generate_parallel_selected(
        count: usize,
        threads: usize,
        read_line: impl Fn(u64) -> Result<[u64; 8], String> + Sync,
        requested: bool,
        aligned_reserve: impl FnOnce(usize) -> Result<Vec<[u64; 8]>, std::collections::TryReserveError>,
    ) -> Result<Self, String> {
        if count > DATASET_TOTAL_ITEMS {
            return Err("Cantidad superior al dataset RandomX V1".into());
        }
        if threads == 0 {
            return Err("El número de hilos debe ser mayor que cero".into());
        }
        let huge_pages = huge_pages_requested()?;
        if huge_pages && count != DATASET_TOTAL_ITEMS {
            return Err("DEEPHASH_HUGEPAGES requiere el dataset completo de RandomX V1".into());
        }

        let mut dataset = Self::allocate(count, requested, huge_pages, aligned_reserve)?;
        if count == 0 {
            return Ok(dataset);
        }
        let lines = dataset.lines_mut();

        let workers = threads.min(count);
        let chunk_size = count.div_ceil(workers);

        std::thread::scope(|scope| -> Result<(), String> {
            let mut handles = Vec::new();

            for (chunk_index, chunk) in lines.chunks_mut(chunk_size).enumerate() {
                let read_line = &read_line;
                handles.push(scope.spawn(move || -> Result<(), String> {
                    let start = chunk_index * chunk_size;

                    for (offset, line) in chunk.iter_mut().enumerate() {
                        let index = start + offset;
                        let address = (index as u64) * 64;

                        *line = read_line(address)?;
                    }

                    Ok(())
                }));
            }

            for handle in handles {
                handle
                    .join()
                    .map_err(|_| "Un hilo de generación falló".to_string())??;
            }

            Ok(())
        })?;

        Ok(dataset)
    }

    fn allocate(
        count: usize,
        requested: bool,
        huge_pages: bool,
        aligned_reserve: impl FnOnce(usize) -> Result<Vec<[u64; 8]>, std::collections::TryReserveError>,
    ) -> Result<Self, String> {
        Self::allocate_with_advice(
            count,
            requested,
            huge_pages,
            aligned_reserve,
            advise_huge_pages,
        )
    }
    fn allocate_with_advice(
        count: usize,
        requested: bool,
        huge_pages: bool,
        aligned_reserve: impl FnOnce(usize) -> Result<Vec<[u64; 8]>, std::collections::TryReserveError>,
        advice: impl FnOnce(&mut Vec<[u64; 8]>, usize) -> Result<(), String>,
    ) -> Result<Self, String> {
        let extra = count.checked_add(1).ok_or("Dataset size overflow")?;
        let candidate = if requested {
            aligned_reserve(extra)
                .ok()
                .filter(|v| v.capacity() >= extra)
        } else {
            None
        };
        let (mut lines, aligned_storage) = if let Some(v) = candidate {
            (v, true)
        } else {
            (
                reserve_lines(count).map_err(|e| format!("Reserva fallida: {e}"))?,
                false,
            )
        };
        let word_offset = if aligned_storage {
            (64 - (lines.as_ptr() as usize) % 64) % 64 / 8
        } else {
            0
        };
        // Same opt-in advice and logical count as the original, before zeroing/fill.
        if huge_pages {
            if let Err(error) = advice(&mut lines, count) {
                // Huge pages are an optional hint for the opt-in allocator.
                // Its owned allocation remains valid with ordinary pages.
                if !requested {
                    return Err(error);
                }
            }
        }
        lines.resize(count + usize::from(aligned_storage), [0; 8]);
        let dataset = Self {
            lines,
            word_offset,
            logical_count: count,
            aligned_storage,
        };
        if aligned_storage {
            assert_eq!(dataset.lines().as_ptr() as usize % 64, 0);
        }
        Ok(dataset)
    }
    fn lines_mut(&mut self) -> &mut [[u64; 8]] {
        let begin = self.word_offset;
        let end = begin + self.logical_count * 8;
        let (lines, remainder) = self.lines.as_flattened_mut()[begin..end].as_chunks_mut::<8>();
        debug_assert!(remainder.is_empty());
        lines
    }

    pub fn read_line(&self, address: u64) -> Result<[u64; 8], String> {
        if address % DATASET_ITEM_SIZE as u64 != 0 {
            return Err("Dirección no alineada a 64 bytes".into());
        }

        let index = usize::try_from(address / DATASET_ITEM_SIZE as u64)
            .map_err(|_| "Índice fuera de rango")?;

        self.lines()
            .get(index)
            .copied()
            .ok_or_else(|| "Línea fuera del prefijo precalculado".into())
    }

    pub(crate) fn lines(&self) -> &[[u64; 8]] {
        let begin = self.word_offset;
        let end = begin + self.logical_count * 8;
        let (lines, remainder) = self.lines.as_flattened()[begin..end].as_chunks::<8>();
        debug_assert!(remainder.is_empty());
        lines
    }

    pub fn line_count(&self) -> usize {
        self.logical_count
    }

    pub fn allocated_bytes(&self) -> usize {
        self.logical_count * DATASET_ITEM_SIZE
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dataset_constants() {
        assert_eq!(DATASET_TOTAL_SIZE, 2_181_038_016);
        assert_eq!(DATASET_TOTAL_ITEMS, 34_078_719);
    }

    #[test]
    #[ignore = "Inicializa la caché RandomX de 256 MiB"]
    fn prefix_matches_light_mode() {
        let light = LightDatasetV1::new(b"test key 000").unwrap();
        let full = FullDatasetV1::generate_prefix(&light, 4096).unwrap();

        assert_eq!(full.line_count(), 4096);
        assert_eq!(full.allocated_bytes(), 262_144);

        for index in [0usize, 1, 17, 255, 1024, 4095] {
            let address = (index * 64) as u64;

            assert_eq!(
                full.read_line(address).unwrap(),
                light.read_line(address).unwrap(),
                "Diferencia en línea {index}"
            );
        }

        assert!(full.read_line(4096 * 64).is_err());
        assert!(full.read_line(1).is_err());

        println!("FULL DATASET PREFIX: OK (4096 líneas)");
    }
}

#[cfg(test)]
mod dataset_alignment_tests {
    use super::*;
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::sync::atomic::{AtomicUsize, Ordering};
    static WATCH: AtomicUsize = AtomicUsize::new(0);
    static FREES: AtomicUsize = AtomicUsize::new(0);
    static SIZE: AtomicUsize = AtomicUsize::new(0);
    struct Observed;
    #[global_allocator]
    static ALLOCATOR: Observed = Observed;
    unsafe impl GlobalAlloc for Observed {
        unsafe fn alloc(&self, l: Layout) -> *mut u8 {
            unsafe { System.alloc(l) }
        }
        unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
            unsafe { System.alloc_zeroed(l) }
        }
        unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
            if WATCH.load(Ordering::Relaxed) == p as usize {
                FREES.fetch_add(1, Ordering::Relaxed);
                SIZE.store(l.size(), Ordering::Relaxed);
            }
            unsafe { System.dealloc(p, l) }
        }
    }
    fn failed(_: usize) -> Result<Vec<[u64; 8]>, std::collections::TryReserveError> {
        let mut v = Vec::<[u64; 8]>::new();
        v.try_reserve_exact(usize::MAX)?;
        unreachable!()
    }
    #[test]
    fn default_enabled_and_explicit_zero_disables() {
        let default = alignment_setting(Err(std::env::VarError::NotPresent)).unwrap();
        assert!(default);
        let enabled = FullDatasetV1::allocate(16, default, false, reserve_lines).unwrap();
        assert!(enabled.aligned_storage);
        assert_eq!(enabled.lines().as_ptr() as usize % 64, 0);
        let off = alignment_setting(Ok("0".into())).unwrap();
        assert!(!off);
        let legacy =
            FullDatasetV1::allocate(16, off, false, |_| panic!("aligned allocation while off"))
                .unwrap();
        assert!(!legacy.aligned_storage);
        assert_eq!(legacy.word_offset, 0);
        assert!(alignment_setting(Ok("1".into())).unwrap());
        assert!(alignment_setting(Ok("invalid".into())).is_err());
    }

    #[test]
    fn aligned_logical_size_zeroes_send_sync() {
        for n in [0, 1, 7, 64, 4096] {
            let d = FullDatasetV1::allocate(n, true, false, reserve_lines).unwrap();
            assert!(d.aligned_storage);
            assert_eq!(d.lines().as_ptr() as usize % 64, 0);
            assert_eq!(d.line_count(), n);
            assert_eq!(d.allocated_bytes(), n * 64);
            assert!(d.lines().iter().flatten().all(|&x| x == 0));
            assert!(d.word_offset < 8);
        }
        fn send_sync<T: Send + Sync>() {}
        send_sync::<FullDatasetV1>();
    }
    #[test]
    fn logical_bounds_and_guards() {
        let mut d = FullDatasetV1::allocate(64, true, false, reserve_lines).unwrap();
        d.lines.fill([0xfeed; 8]);
        d.lines_mut().fill([0; 8]);
        d.lines_mut()[0] = [1; 8];
        d.lines_mut()[63] = [2; 8];
        assert_eq!(d.read_line(0).unwrap(), [1; 8]);
        assert_eq!(d.read_line(63 * 64).unwrap(), [2; 8]);
        assert!(d.read_line(64 * 64).is_err());
        assert!(d.read_line(1).is_err());
        let words = d.lines.as_flattened();
        assert!(words[..d.word_offset].iter().all(|&x| x == 0xfeed));
        assert!(words[d.word_offset + 64 * 8..].iter().all(|&x| x == 0xfeed));
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                d.lines_mut()[64] = [3; 8]
            }))
            .is_err()
        );
    }
    #[test]
    fn disabled_does_not_invoke_aligned_allocator() {
        let d = FullDatasetV1::allocate(16, false, false, |_| panic!("disabled allocator invoked"))
            .unwrap();
        assert!(!d.aligned_storage);
        assert_eq!(d.word_offset, 0);
        assert_eq!(d.lines.len(), 16);
    }
    #[test]
    fn failed_reservation_falls_back() {
        let mut d = FullDatasetV1::allocate(16, true, false, failed).unwrap();
        assert!(!d.aligned_storage);
        assert_eq!(d.word_offset, 0);
        assert_eq!(d.lines.len(), 16);
        d.lines_mut()[15] = [u64::MAX; 8];
        assert_eq!(d.read_line(15 * 64).unwrap(), [u64::MAX; 8]);
    }
    #[test]
    fn insufficient_capacity_falls_back() {
        let d = FullDatasetV1::allocate(16, true, false, |_| Ok(Vec::new())).unwrap();
        assert!(!d.aligned_storage);
        assert_eq!(d.line_count(), 16);
        assert_eq!(d.lines.len(), 16);
    }
    #[test]
    fn drop_original_owner_exactly_once() {
        for mode in 0..3 {
            let d = if mode == 2 {
                FullDatasetV1::allocate(128, true, false, failed)
            } else {
                FullDatasetV1::allocate(128, mode == 1, false, reserve_lines)
            }
            .unwrap();
            let pointer = d.lines.as_ptr() as usize;
            let bytes = d.lines.capacity() * 64;
            FREES.store(0, Ordering::Relaxed);
            SIZE.store(0, Ordering::Relaxed);
            WATCH.store(pointer, Ordering::Relaxed);
            drop(d);
            WATCH.store(0, Ordering::Relaxed);
            assert_eq!(FREES.load(Ordering::Relaxed), 1);
            assert_eq!(SIZE.load(Ordering::Relaxed), bytes);
        }
    }
    #[test]
    fn repeated_allocations_and_matching_generation() {
        for n in 1..65 {
            let mut a = FullDatasetV1::allocate(n, false, false, reserve_lines).unwrap();
            let mut b = FullDatasetV1::allocate(n, true, false, reserve_lines).unwrap();
            for (i, (x, y)) in a.lines_mut().iter_mut().zip(b.lines_mut()).enumerate() {
                *x = [i as u64; 8];
                *y = *x;
            }
            assert_eq!(a.lines(), b.lines());
            assert_eq!(b.lines().as_ptr() as usize % 64, 0);
        }
    }
    #[test]
    fn failed_thp_advice_keeps_valid_memory_and_legacy_error() {
        let mut d = FullDatasetV1::allocate_with_advice(16, true, true, reserve_lines, |_, _| {
            Err("THP unavailable".into())
        })
        .unwrap();
        assert!(d.aligned_storage);
        assert_eq!(d.lines().as_ptr() as usize % 64, 0);
        d.lines_mut()[15] = [123; 8];
        assert_eq!(d.read_line(15 * 64).unwrap(), [123; 8]);
        assert!(
            FullDatasetV1::allocate_with_advice(16, false, true, reserve_lines, |_, _| Err(
                "THP unavailable".into()
            ))
            .is_err()
        );
    }
    #[test]
    #[ignore = "Dataset completo: vector oficial key001 y contenido sin THP"]
    fn full_aligned_without_thp_vector() {
        use crate::randomx::{chain::ExecutionMode, hash::hash_v1};
        use crate::vm::scratchpad::Scratchpad;
        use sha2::{Digest, Sha256};
        let light = LightDatasetV1::new(b"test key 001").unwrap();
        let d = FullDatasetV1::generate_parallel_selected(
            DATASET_TOTAL_ITEMS,
            6,
            light.native_reader().unwrap(),
            true,
            reserve_lines,
        )
        .unwrap();
        assert!(d.aligned_storage);
        assert_eq!(d.lines().as_ptr() as usize % 64, 0);
        assert_eq!(d.allocated_bytes(), DATASET_TOTAL_SIZE);
        let bytes = unsafe {
            std::slice::from_raw_parts(d.lines().as_ptr().cast::<u8>(), DATASET_TOTAL_SIZE)
        };
        let checksum: String = Sha256::digest(bytes)
            .iter()
            .map(|x| format!("{x:02x}"))
            .collect();
        assert_eq!(
            checksum,
            "1a25af9f71b7f5c00a9e8da6996974b054528c09ddb589eee0eafad3db4a0241"
        );
        let digest = hash_v1(
            b"sed do eiusmod tempor incididunt ut labore et dolore magna aliqua",
            &mut Scratchpad::new(),
            ExecutionMode::Full,
            Some(&d),
            |address| d.read_line(address),
        )
        .unwrap();
        let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(
            hex,
            "e9ff4503201c0c2cca26d285c93ae883f9b1d30c9eb240b820756f2d5a7905fc"
        );
    }
    #[test]
    #[ignore = "Genera dataset completo para fallback y vector oficial"]
    fn full_fallback_vector() {
        use crate::randomx::{chain::ExecutionMode, hash::hash_v1};
        use crate::vm::scratchpad::Scratchpad;
        let light = LightDatasetV1::new(b"test key 000").unwrap();
        let d = FullDatasetV1::generate_parallel_selected(
            DATASET_TOTAL_ITEMS,
            6,
            light.native_reader().unwrap(),
            true,
            failed,
        )
        .unwrap();
        assert!(!d.aligned_storage);
        assert_eq!(d.allocated_bytes(), DATASET_TOTAL_SIZE);
        let digest = hash_v1(
            b"This is a test",
            &mut Scratchpad::new(),
            ExecutionMode::Full,
            Some(&d),
            |address| d.read_line(address),
        )
        .unwrap();
        let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(
            hex,
            "639183aae1bf4c9a35884cb46b09cad9175f04efd7684e7262a0ac1c2f0b4e3f"
        );
    }
}
