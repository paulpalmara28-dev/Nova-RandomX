//! CLI de DEEPHASH: cálculo de digests, verificación del vector oficial y
//! benchmark local.
//!
//! ```text
//! deephash hash  [--key K] [--input TEXTO | --hex HEX] [--light] [--mode M]
//! deephash bench [--key K] [--threads N] [--count N] [--samples N] [--light] [--mode M]
//! deephash vector
//! ```
//!
//! `--mode` acepta `interpreter`, `hybrid` (por defecto) o `full`.

use deephash::{Engine, Mode};
use std::time::Instant;

const OFFICIAL_VECTOR: &str = "639183aae1bf4c9a35884cb46b09cad9175f04efd7684e7262a0ac1c2f0b4e3f";
const DEFAULT_KEY: &str = "test key 000";

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if let Err(error) = run(&args) {
        eprintln!("error: {error}");
        std::process::exit(1);
    }
}

fn run(args: &[String]) -> Result<(), String> {
    match args.first().map(String::as_str) {
        Some("hash") => cmd_hash(args),
        Some("bench") => cmd_bench(args),
        Some("vector") => cmd_vector(),
        Some("help") | Some("--help") | Some("-h") | None => {
            print_help();
            Ok(())
        }
        Some(other) => Err(format!("subcomando desconocido: {other}")),
    }
}

fn print_help() {
    println!("DEEPHASH {}", env!("CARGO_PKG_VERSION"));
    println!("  deephash hash   [--key K] [--input T | --hex H] [--light] [--mode M]");
    println!("  deephash bench  [--key K] [--threads N] [--count N] [--samples N] [--light] [--mode M]");
    println!("  deephash vector");
    println!("modos: interpreter | hybrid (defecto) | full");
}

fn flag(args: &[String], name: &str) -> bool {
    args.iter().any(|a| a == name)
}

fn value(args: &[String], name: &str) -> Option<String> {
    let prefix = format!("{name}=");
    for (i, a) in args.iter().enumerate() {
        if let Some(v) = a.strip_prefix(&prefix) {
            return Some(v.to_string());
        }
        if a == name {
            if let Some(v) = args.get(i + 1) {
                return Some(v.clone());
            }
        }
    }
    None
}

fn number<T: std::str::FromStr>(args: &[String], name: &str, default: T) -> Result<T, String> {
    match value(args, name) {
        None => Ok(default),
        Some(raw) => raw
            .parse::<T>()
            .map_err(|_| format!("valor inválido para {name}: {raw}")),
    }
}

fn parse_mode(args: &[String]) -> Result<Mode, String> {
    match value(args, "--mode").as_deref().unwrap_or("hybrid") {
        "interpreter" => Ok(Mode::Interpreter),
        "hybrid" => Ok(Mode::Hybrid),
        "full" => Ok(Mode::Full),
        other => Err(format!("modo inválido: {other}")),
    }
}

fn unhex(text: &str) -> Result<Vec<u8>, String> {
    let cleaned: String = text.chars().filter(|c| !c.is_whitespace()).collect();
    if cleaned.len() % 2 != 0 {
        return Err("el hexadecimal tiene longitud impar".into());
    }
    (0..cleaned.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&cleaned[i..i + 2], 16).map_err(|e| e.to_string()))
        .collect()
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn build_engine(args: &[String]) -> Result<(Engine, f64), String> {
    let key = value(args, "--key").unwrap_or_else(|| DEFAULT_KEY.to_string());
    let init_threads = number(args, "--init-threads", 6usize)?;
    let start = Instant::now();
    let engine = if flag(args, "--light") {
        Engine::light(key.as_bytes())?
    } else {
        Engine::full(key.as_bytes(), init_threads)?
    };
    Ok((engine, start.elapsed().as_secs_f64()))
}

fn cmd_hash(args: &[String]) -> Result<(), String> {
    let input = match value(args, "--hex") {
        Some(h) => unhex(&h)?,
        None => value(args, "--input")
            .unwrap_or_else(|| "This is a test".to_string())
            .into_bytes(),
    };
    let mode = parse_mode(args)?;
    let (engine, init_s) = build_engine(args)?;
    let mut vm = engine.vm(mode)?;
    let start = Instant::now();
    let digest = vm.hash(&input)?;
    let elapsed = start.elapsed().as_secs_f64();
    println!("engine={}", if engine.is_full() { "full" } else { "light" });
    println!("mode={}", mode.name());
    println!("init_s={init_s:.6}");
    println!("memory_mib={}", engine.memory_bytes() / (1024 * 1024));
    println!("hash_s={elapsed:.6}");
    println!("digest={}", hex(&digest));
    Ok(())
}

fn cmd_vector() -> Result<(), String> {
    let engine = Engine::light(DEFAULT_KEY.as_bytes())?;
    let mut vm = engine.vm(Mode::Hybrid)?;
    let digest = vm.hash(b"This is a test")?;
    let actual = hex(&digest);
    println!("expected={OFFICIAL_VECTOR}");
    println!("actual={actual}");
    if actual != OFFICIAL_VECTOR {
        return Err("el vector oficial no coincide".into());
    }
    println!("vector=PASS");
    Ok(())
}

fn cmd_bench(args: &[String]) -> Result<(), String> {
    let threads = number(
        args,
        "--threads",
        std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1),
    )?;
    let count = number(args, "--count", 1024u64)?;
    let samples = number(args, "--samples", 3u64)?;
    if threads == 0 || count == 0 || samples == 0 || count < threads as u64 {
        return Err("se requiere threads >= 1, samples >= 1 y count >= threads".into());
    }
    let mode = parse_mode(args)?;
    let (engine, init_s) = build_engine(args)?;

    println!("engine={}", if engine.is_full() { "full" } else { "light" });
    println!("mode={}", mode.name());
    println!("threads={threads}");
    println!("count={count}");
    println!("samples={samples}");
    println!("init_s={init_s:.6}");
    println!("memory_mib={}", engine.memory_bytes() / (1024 * 1024));

    let mut rates = Vec::with_capacity(samples as usize);
    for sample in 0..samples {
        let ready = std::sync::Barrier::new(threads + 1);
        let start = std::sync::Barrier::new(threads + 1);
        let elapsed = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(threads);
            for worker in 0..threads {
                let (ready, start, engine) = (&ready, &start, &engine);
                handles.push(scope.spawn(move || {
                    let mut vm = engine.vm(mode).expect("vm");
                    let begin = sample * count + worker as u64 * count / threads as u64;
                    let end = sample * count + (worker + 1) as u64 * count / threads as u64;
                    let mut input = [0u8; 80];
                    input[..8].copy_from_slice(&(u64::MAX - worker as u64).to_le_bytes());
                    std::hint::black_box(vm.hash(&input).expect("warmup"));
                    let mut produced = 0u64;
                    ready.wait();
                    start.wait();
                    for nonce in begin..end {
                        input[..8].copy_from_slice(&nonce.to_le_bytes());
                        std::hint::black_box(vm.hash(std::hint::black_box(&input)).expect("hash"));
                        produced += 1;
                    }
                    produced
                }));
            }
            ready.wait();
            let now = Instant::now();
            start.wait();
            let produced: u64 = handles.into_iter().map(|h| h.join().expect("join")).sum();
            let seconds = now.elapsed().as_secs_f64();
            assert_eq!(produced, count);
            (seconds, produced)
        })
        .0;
        let rate = count as f64 / elapsed;
        rates.push(rate);
        println!("sample={sample} elapsed_s={elapsed:.6} hps={rate:.3}");
    }

    rates.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let median = if rates.len() % 2 == 1 {
        rates[rates.len() / 2]
    } else {
        (rates[rates.len() / 2 - 1] + rates[rates.len() / 2]) / 2.0
    };
    println!("median_hps={median:.3}");
    println!("min_hps={:.3}", rates[0]);
    println!("max_hps={:.3}", rates[rates.len() - 1]);
    Ok(())
}
