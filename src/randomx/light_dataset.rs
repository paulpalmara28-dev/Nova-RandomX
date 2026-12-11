use crate::crypto::blake2_generator::Blake2Generator;
use crate::memory::argon2d::Argon2Block;
use crate::memory::cache::generate_cache;
use crate::memory::dataset::{
    PreparedSuperscalarProgram, init_dataset_item_prepared, prepare_superscalar_programs,
};
use crate::superscalar::generator::{GeneratedProgram, generate_superscalar};
use crate::vm::jit::full::NativeDataset;
use std::sync::OnceLock;

pub const RANDOMX_CACHE_BLOCKS: usize = 262_144;
pub const RANDOMX_CACHE_PASSES: u32 = 3;
pub const RANDOMX_SUPERSCALAR_PROGRAMS: usize = 8;

pub struct LightDatasetV1 {
    cache: Vec<Argon2Block>,
    programs: Vec<PreparedSuperscalarProgram>,
    native: OnceLock<Result<NativeDataset, String>>,
}

impl LightDatasetV1 {
    pub fn new(key: &[u8]) -> Result<Self, String> {
        let cache = generate_cache(key, RANDOMX_CACHE_BLOCKS, RANDOMX_CACHE_PASSES);

        let mut generator = Blake2Generator::new(key, 0);
        let mut programs = Vec::with_capacity(RANDOMX_SUPERSCALAR_PROGRAMS);

        for _ in 0..RANDOMX_SUPERSCALAR_PROGRAMS {
            programs.push(generate_superscalar(&mut generator)?);
        }

        let programs = prepare_superscalar_programs(&programs)?;

        Ok(Self {
            cache,
            programs,
            native: OnceLock::new(),
        })
    }

    /// La dirección recibida está expresada en bytes.
    /// Cada línea del dataset contiene 64 bytes.
    pub fn read_line(&self, address: u64) -> Result<[u64; 8], String> {
        if address % 64 != 0 {
            return Err(format!("Dirección de dataset no alineada: {address}"));
        }

        let item_number = address / 64;

        init_dataset_item_prepared(&self.cache, &self.programs, item_number)
    }

    pub(crate) fn native_reader(
        &self,
    ) -> Result<impl Fn(u64) -> Result<[u64; 8], String> + Sync + '_, String> {
        let native = self
            .native
            .get_or_init(|| NativeDataset::new(&self.programs))
            .as_ref()
            .map_err(Clone::clone)?;
        Ok(move |address| {
            if address % 64 != 0 {
                return Err(format!("Dirección de dataset no alineada: {address}"));
            }
            Ok(native.item(&self.cache, address / 64))
        })
    }

    pub fn cache_bytes(&self) -> usize {
        self.cache.len() * 1024
    }

    pub fn program_count(&self) -> usize {
        self.programs.len()
    }
}

pub(crate) fn native_dataset_requested() -> Result<bool, String> {
    match std::env::var("DEEPHASH_DATASET_MODE") {
        Err(std::env::VarError::NotPresent) => Ok(true),
        Ok(mode) if mode == "interpreter" => Ok(false),
        Ok(mode) if mode == "native" => Ok(true),
        _ => Err("DEEPHASH_DATASET_MODE debe ser interpreter o native".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constants_match_randomx_v1() {
        assert_eq!(RANDOMX_CACHE_BLOCKS, 262_144);
        assert_eq!(RANDOMX_CACHE_PASSES, 3);
        assert_eq!(RANDOMX_SUPERSCALAR_PROGRAMS, 8);
    }

    #[test]
    fn cache_size_is_256_mib() {
        assert_eq!(RANDOMX_CACHE_BLOCKS * 1024, 268_435_456);
    }

    #[test]
    #[ignore = "Genera la caché RandomX completa de 256 MiB"]
    fn native_dataset_matches_official_items() {
        let dataset = LightDatasetV1::new(b"test key 000").unwrap();
        let read = dataset.native_reader().unwrap();
        assert!(read(1).is_err());
        for line in include_str!("../../tests/vectors/randomx_dataset_full.txt").lines() {
            let mut fields = line.split_whitespace();
            let Some(item) = fields.next() else { continue };
            let address = item.parse::<u64>().unwrap() * 64;
            let expected: [u64; 8] =
                std::array::from_fn(|_| u64::from_str_radix(fields.next().unwrap(), 16).unwrap());
            assert!(fields.next().is_none());
            assert_eq!(read(address).unwrap(), expected, "item {item}");
            assert_eq!(dataset.read_line(address).unwrap(), expected, "item {item}");
        }
    }
}
