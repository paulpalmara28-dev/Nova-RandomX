//! Ejemplo mínimo de integración de DEEPHASH como biblioteca.
//!
//! Ejecutar con:
//!
//! ```text
//! cargo run --release --example hash
//! ```
//!
//! El ejemplo genera el dataset completo (~2,18 GB). Use `Engine::light` si
//! necesita menos memoria.

use deephash::{Engine, Mode};

fn hex(digest: &[u8]) -> String {
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // La clave ("key") es la semilla de la caché/dataset. En Monero cambia cada
    // 2048 bloques; aquí se usa la clave de prueba de la especificación.
    let engine = Engine::full(b"test key 000", 6)?;
    println!(
        "motor Full listo: {} MiB",
        engine.memory_bytes() / (1024 * 1024)
    );

    // Un `Vm` por hilo. Comparar los tres modos sirve como comprobación de que
    // el JIT y el intérprete coinciden.
    let mut results = Vec::new();
    for mode in [Mode::Interpreter, Mode::Hybrid, Mode::Full] {
        let mut vm = engine.vm(mode)?;
        let digest = vm.hash(b"This is a test")?;
        println!("{:<12} {}", mode.name(), hex(&digest));
        results.push(digest);
    }

    assert_eq!(results[0], results[1], "JIT e interprete discrepan");
    assert_eq!(results[0], results[2], "FullLoop e interprete discrepan");

    let expected = "639183aae1bf4c9a35884cb46b09cad9175f04efd7684e7262a0ac1c2f0b4e3f";
    assert_eq!(hex(&results[0]), expected, "no coincide con el vector oficial");
    println!("vector oficial: OK");

    Ok(())
}
