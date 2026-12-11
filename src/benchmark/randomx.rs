use crate::randomx::chain::ExecutionMode;
use crate::vm::scratchpad::{SCRATCHPAD_L3_SIZE, Scratchpad};
use std::hint::black_box;
use std::sync::Barrier;
use std::time::Instant;

pub const KEY: &[u8] = b"test key 000";

pub struct Options {
    count: u32,
    threads: u32,
    samples: u32,
    modes: Vec<ExecutionMode>,
    pub init_threads: usize,
}

impl Options {
    pub fn parse() -> Result<Self, String> {
        let mut args = std::env::args().skip(1);
        let count = parse_count(args.next(), "10", "hashes")?;
        let modes = match args.next().as_deref().unwrap_or("interpreter") {
            "interpreter" => vec![ExecutionMode::Interpreter],
            "jit" => vec![ExecutionMode::jit_from_env()?],
            "hybrid" => vec![ExecutionMode::Hybrid],
            "full" => vec![ExecutionMode::Full],
            "compare" => vec![ExecutionMode::Interpreter, ExecutionMode::jit_from_env()?],
            "all" => vec![
                ExecutionMode::Interpreter,
                ExecutionMode::Hybrid,
                ExecutionMode::Full,
            ],
            _ => return Err("Modo: interpreter, jit, hybrid, full, compare o all".into()),
        };
        let threads = parse_count(args.next(), "1", "hilos")?;
        let samples = parse_count(args.next(), "1", "muestras")?;
        let init_threads = parse_count(args.next(), "6", "hilos de inicialización")? as usize;
        if args.next().is_some() || threads > count || threads > 256 || init_threads > 256 {
            return Err("Uso: [hashes] [modo] [hilos <= hashes y <= 256] [muestras] [hilos de inicialización <= 256]".into());
        }
        Ok(Self {
            count,
            threads,
            samples,
            modes,
            init_threads,
        })
    }

    pub fn run(
        &self,
        dataset_mode: &str,
        shared_bytes: usize,
        init: Instant,
        hash: impl Fn(&[u8], &mut Scratchpad, ExecutionMode) -> Result<[u8; 32], String> + Sync,
    ) -> Result<(), String> {
        println!(
            "dataset={dataset_mode} init_s={:.3} hashes_per_sample={} threads={} samples={} shared_bytes={} scratchpad_bytes_per_thread={SCRATCHPAD_L3_SIZE}",
            init.elapsed().as_secs_f64(),
            self.count,
            self.threads,
            self.samples,
            shared_bytes,
        );
        if std::env::var_os("DEEPHASH_PERF_WAIT").is_some() {
            println!("PERF_READY pid={}", std::process::id());
            std::thread::sleep(std::time::Duration::from_secs(15));
        }

        // A sample uses a disjoint nonce range. Comparison runs use identical inputs.
        let mut rates = vec![Vec::new(); self.modes.len()];
        for sample in 0..self.samples {
            let mut expected = None;
            // Alternate the run order across samples to reduce thermal/order bias.
            for position in 0..self.modes.len() {
                let index = (sample as usize + position) % self.modes.len();
                let mode = self.modes[index];
                let (elapsed, checksum) = self.sample(sample, mode, &hash)?;
                if expected.is_some_and(|previous| previous != checksum) {
                    return Err(format!("Los hashes difieren en la muestra {}", sample + 1));
                }
                expected = Some(checksum);
                let rate = f64::from(self.count) / elapsed;
                rates[index].push(rate);
                println!(
                    "sample={} mode={} elapsed_s={elapsed:.6} hps={rate:.3} hps_per_thread={:.3} ms_per_hash_wall={:.3} xor={}",
                    sample + 1,
                    mode.label(),
                    rate / f64::from(self.threads),
                    1000.0 / rate,
                    checksum
                        .iter()
                        .map(|byte| format!("{byte:02x}"))
                        .collect::<String>(),
                );
            }
        }
        for (&mode, values) in self.modes.iter().zip(&mut rates) {
            values.sort_unstable_by(f64::total_cmp);
            let middle = values.len() / 2;
            let median = (values[middle] + values[(values.len() - 1) / 2]) / 2.0;
            println!(
                "mode={} median_hps={median:.3} min_hps={:.3} max_hps={:.3}",
                mode.label(),
                values[0],
                values[values.len() - 1],
            );
        }
        Ok(())
    }

    fn sample(
        &self,
        sample: u32,
        mode: ExecutionMode,
        hash: &(impl Fn(&[u8], &mut Scratchpad, ExecutionMode) -> Result<[u8; 32], String> + Sync),
    ) -> Result<(f64, [u8; 32]), String> {
        let ready = Barrier::new(self.threads as usize + 1);
        let start = Barrier::new(self.threads as usize + 1);
        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            let sample_base = u64::from(sample) * u64::from(self.count);
            for worker in 0..u64::from(self.threads) {
                let begin = sample_base + worker * u64::from(self.count) / u64::from(self.threads);
                let end =
                    sample_base + (worker + 1) * u64::from(self.count) / u64::from(self.threads);
                let (ready, start) = (&ready, &start);
                handles.push(scope.spawn(move || -> Result<[u8; 32], String> {
                    let mut scratchpad = Scratchpad::new();
                    let mut input = [0u8; 80];
                    input[..8].copy_from_slice(&(u64::MAX - worker).to_le_bytes());
                    let warmup = hash(&input, &mut scratchpad, mode);
                    ready.wait();
                    start.wait();
                    black_box(warmup?);
                    let mut checksum = [0; 32];
                    for nonce in begin..end {
                        input[..8].copy_from_slice(&nonce.to_le_bytes());
                        xor(
                            &mut checksum,
                            hash(black_box(&input), &mut scratchpad, mode)?,
                        );
                    }
                    Ok(checksum)
                }));
            }
            ready.wait();
            let timer = Instant::now();
            start.wait();
            let mut checksum = [0; 32];
            for handle in handles {
                xor(
                    &mut checksum,
                    handle.join().map_err(|_| "Falló un hilo de hashing")??,
                );
            }
            Ok((timer.elapsed().as_secs_f64(), checksum))
        })
    }
}

fn parse_count(arg: Option<String>, default: &str, label: &str) -> Result<u32, String> {
    let value = arg
        .as_deref()
        .unwrap_or(default)
        .parse::<u32>()
        .map_err(|err| format!("{label}: {err}"))?;
    if value == 0 {
        return Err(format!("{label} debe ser mayor que cero"));
    }
    Ok(value)
}

fn xor(checksum: &mut [u8; 32], digest: [u8; 32]) {
    for (byte, hash_byte) in checksum.iter_mut().zip(digest) {
        *byte ^= hash_byte;
    }
}
