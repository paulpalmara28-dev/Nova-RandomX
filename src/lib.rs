//! # DEEPHASH
//!
//! Motor de proof-of-work **RandomX v1** implementado íntegramente en Rust, sin
//! dependencias de C/C++ en tiempo de compilación ni de ejecución.
//!
//! ## Estado
//!
//! - RandomX **v1** únicamente. No implementa RandomX v2.
//! - Verificado contra la implementación oficial en x86-64 (Windows y Linux),
//!   modo Full e intérprete/JIT. **ARM64 no está validado en hardware.**
//! - Modo Full (dataset de ~2,18 GB) y modo Light (caché de 256 MiB).
//!
//! ## Ejemplo
//!
//! ```no_run
//! use deephash::{Engine, Mode};
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! // Un `Engine` puede compartirse entre hilos; cada hilo usa su propio `Vm`.
//! let engine = Engine::full(b"test key 000", 6)?;
//! let mut vm = engine.vm(Mode::Hybrid)?;
//! let digest = vm.hash(b"This is a test")?;
//! assert_eq!(
//!     format!("{}", hex(&digest)),
//!     "639183aae1bf4c9a35884cb46b09cad9175f04efd7684e7262a0ac1c2f0b4e3f"
//! );
//! # Ok(())
//! # }
//! # fn hex(d: &[u8]) -> String { d.iter().map(|b| format!("{b:02x}")).collect() }
//! ```
//!
//! ## Modelo de uso
//!
//! 1. Se construye **un** [`Engine`] (caro: genera el dataset o la caché).
//! 2. Cada hilo de trabajo crea su propio [`Vm`] a partir del motor.
//! 3. Los digests se calculan con [`Vm::hash`].
//!
//! El motor es de solo lectura tras la construcción y puede compartirse; la
//! memoria de la VM (scratchpad de 2 MiB) es privada de cada hilo.

#![forbid(unsafe_op_in_unsafe_fn)]
#![warn(missing_docs)]

mod crypto;
mod memory;
mod randomx;
mod superscalar;
mod vm;

pub mod api;

pub use api::{CACHE_BYTES, DATASET_BYTES, Engine, Error, HASH_SIZE, Mode, Vm};
