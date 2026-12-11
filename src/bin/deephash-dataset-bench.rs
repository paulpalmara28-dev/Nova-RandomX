#[path = "../crypto/mod.rs"]
mod crypto;
#[path = "../memory/mod.rs"]
mod memory;
#[path = "../randomx/mod.rs"]
mod randomx;
#[path = "../superscalar/mod.rs"]
mod superscalar;
#[path = "../vm/mod.rs"]
mod vm;

use randomx::full_dataset::{DATASET_TOTAL_ITEMS, FullDatasetV1};
use randomx::light_dataset::LightDatasetV1;
use std::time::Instant;

fn main() -> Result<(), String> {
    let count: usize = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "100000".into())
        .parse()
        .map_err(|e| format!("Cantidad inválida: {e}"))?;

    if count == 0 || count > DATASET_TOTAL_ITEMS {
        return Err("Cantidad fuera de rango".into());
    }

    println!("===== DEEPHASH DATASET BENCHMARK =====");
    println!("Líneas solicitadas: {count}");

    let start = Instant::now();
    let light = LightDatasetV1::new(b"test key 000")?;
    println!("Inicialización: {:.3} s", start.elapsed().as_secs_f64());

    let start = Instant::now();
    let dataset = FullDatasetV1::generate_prefix(&light, count)?;
    let elapsed = start.elapsed().as_secs_f64();

    println!("Generación: {:.3} s", elapsed);
    println!("Líneas/s: {:.2}", count as f64 / elapsed);
    println!(
        "Memoria: {:.2} MiB",
        dataset.allocated_bytes() as f64 / 1_048_576.0
    );

    let estimated = elapsed * DATASET_TOTAL_ITEMS as f64 / count as f64;

    println!("Estimación Full Mode: {:.2} minutos", estimated / 60.0);

    Ok(())
}
