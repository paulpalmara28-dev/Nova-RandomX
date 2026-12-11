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

    println!("===== DEEPHASH PARALLEL DATASET =====");
    println!("Líneas: {count}");

    let start = Instant::now();
    let light = LightDatasetV1::new(b"test key 000")?;
    println!("Inicialización: {:.3} s", start.elapsed().as_secs_f64());

    for threads in [1usize, 2, 4, 6] {
        println!("\nProbando {threads} hilos...");

        let start = Instant::now();

        let dataset = FullDatasetV1::generate_prefix_parallel(&light, count, threads)?;

        let elapsed = start.elapsed().as_secs_f64();

        // Verificación de posiciones repartidas por el dataset.
        for index in [0, count / 4, count / 2, count - 1] {
            let address = (index as u64) * 64;

            assert_eq!(
                dataset.read_line(address)?,
                light.read_line(address)?,
                "Diferencia en línea {index}"
            );
        }

        let rate = count as f64 / elapsed;
        let estimated = DATASET_TOTAL_ITEMS as f64 / rate / 60.0;

        println!("Tiempo: {:.3} s", elapsed);
        println!("Velocidad: {:.2} líneas/s", rate);
        println!("Estimación Full: {:.2} min", estimated);
        println!("Verificación: OK");
    }

    Ok(())
}
