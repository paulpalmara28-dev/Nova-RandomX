//! API pública de DEEPHASH.
//!
//! Este módulo es la única superficie estable del crate. Los módulos internos
//! (`crypto`, `memory`, `vm`, `randomx`, `superscalar`) no forman parte de la
//! API pública y pueden cambiar sin aviso.

use crate::randomx::chain::ExecutionMode;
use crate::randomx::full_dataset::DATASET_TOTAL_SIZE;
use crate::randomx::full_hash::RandomXFullV1;
use crate::randomx::hash::RandomXLightV1;
use crate::randomx::light_dataset::RANDOMX_CACHE_BLOCKS;
use crate::vm::scratchpad::Scratchpad;

/// Tamaño de un digest RandomX, en bytes.
pub const HASH_SIZE: usize = 32;

/// Bytes de la caché de RandomX (modo Light).
pub const CACHE_BYTES: usize = RANDOMX_CACHE_BLOCKS * 1024;

/// Bytes del dataset de RandomX (modo Full).
pub const DATASET_BYTES: usize = DATASET_TOTAL_SIZE;

/// Error de inicialización o de cálculo.
///
/// Es un tipo opaco con mensaje: el motor interno devuelve `String` y ese
/// detalle se conserva tal cual para no perder información de diagnóstico.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error {
    message: String,
}

impl Error {
    /// Construye un error a partir de un mensaje.
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }

    /// Mensaje de diagnóstico.
    pub fn message(&self) -> &str {
        &self.message
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for Error {}

impl From<String> for Error {
    fn from(message: String) -> Self {
        Self { message }
    }
}

impl From<Error> for String {
    fn from(error: Error) -> Self {
        error.message
    }
}

/// Modo de ejecución de la VM.
///
/// Los tres modos producen **el mismo digest**; solo cambia el motor que ejecuta
/// las instrucciones.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Mode {
    /// Intérprete: la referencia de corrección. El más lento.
    Interpreter,
    /// JIT compilado por Cranelift sobre bloques de programa. Equilibrio por
    /// defecto entre rapidez de compilación y rapidez de ejecución.
    #[default]
    Hybrid,
    /// Emisor propio del bucle interno completo. Solo válido con dataset Full.
    Full,
}

impl Mode {
    fn internal(self) -> ExecutionMode {
        match self {
            Mode::Interpreter => ExecutionMode::Interpreter,
            Mode::Hybrid => ExecutionMode::Hybrid,
            Mode::Full => ExecutionMode::Full,
        }
    }

    /// Nombre estable del modo, útil en registros y benchmarks.
    pub fn name(self) -> &'static str {
        match self {
            Mode::Interpreter => "interpreter",
            Mode::Hybrid => "hybrid",
            Mode::Full => "full",
        }
    }
}

enum Kind {
    Full(RandomXFullV1),
    Light(RandomXLightV1),
}

/// Motor RandomX inicializado.
///
/// Contiene el dataset (modo Full) o la caché (modo Light) y es de solo lectura
/// tras la construcción. Se puede compartir por referencia entre hilos
/// (`Engine: Send + Sync`); la mutabilidad vive en cada [`Vm`].
pub struct Engine {
    kind: Kind,
}

impl Engine {
    /// Construye un motor en **modo Full** generando el dataset completo.
    ///
    /// `init_threads` es el número de hilos usados durante la generación; no
    /// afecta al resultado. Requiere ~2,18 GB de memoria residente.
    pub fn full(key: &[u8], init_threads: usize) -> Result<Self, Error> {
        if init_threads == 0 {
            return Err(Error::new("init_threads debe ser >= 1"));
        }
        Ok(Self {
            kind: Kind::Full(RandomXFullV1::new(key, init_threads)?),
        })
    }

    /// Construye un motor en **modo Light** generando la caché de 256 MiB.
    ///
    /// Es la modalidad adecuada para verificar bloques con poca memoria.
    pub fn light(key: &[u8]) -> Result<Self, Error> {
        Ok(Self {
            kind: Kind::Light(RandomXLightV1::new(key)?),
        })
    }

    /// `true` si el motor tiene dataset completo.
    pub fn is_full(&self) -> bool {
        matches!(self.kind, Kind::Full(_))
    }

    /// Memoria retenida por el dataset o la caché, en bytes.
    pub fn memory_bytes(&self) -> usize {
        match &self.kind {
            Kind::Full(dataset) => dataset.dataset_bytes(),
            Kind::Light(_) => CACHE_BYTES,
        }
    }

    /// Crea una VM con su propio scratchpad para este hilo.
    ///
    /// `Mode::Full` solo es válido con un motor Full; en modo Light devuelve
    /// error en lugar de ejecutar una ruta no soportada.
    pub fn vm(&self, mode: Mode) -> Result<Vm<'_>, Error> {
        if matches!(self.kind, Kind::Light(_)) && mode == Mode::Full {
            return Err(Error::new(
                "Mode::Full requiere un motor Full; use Mode::Hybrid en modo Light",
            ));
        }
        Ok(Vm {
            engine: self,
            scratchpad: Scratchpad::new(),
            mode: mode.internal(),
        })
    }

    /// Atajo: crea una VM temporal, calcula un digest y la descarta.
    ///
    /// Para más de un hash en el mismo hilo, reutilice [`Engine::vm`]: construir
    /// una VM asigna 2 MiB de scratchpad.
    pub fn hash(&self, input: &[u8]) -> Result<[u8; HASH_SIZE], Error> {
        let mut vm = self.vm(Mode::default())?;
        vm.hash(input)
    }
}

/// VM de RandomX ligada a un [`Engine`] y a un hilo.
///
/// No es `Sync`: una VM pertenece a un único hilo. Cada hilo de trabajo debe
/// crear la suya.
pub struct Vm<'a> {
    engine: &'a Engine,
    scratchpad: Scratchpad,
    mode: ExecutionMode,
}

impl Vm<'_> {
    /// Calcula el digest RandomX de `input`.
    ///
    /// Los digests son deterministas: la misma entrada y la misma clave producen
    /// siempre el mismo resultado, en cualquier modo y en cualquier hilo.
    pub fn hash(&mut self, input: &[u8]) -> Result<[u8; HASH_SIZE], Error> {
        let result = match &self.engine.kind {
            Kind::Full(engine) => engine.hash_in(input, &mut self.scratchpad, self.mode),
            Kind::Light(engine) => engine.hash_in(input, &mut self.scratchpad, self.mode),
        };
        result.map_err(Error::new)
    }

    /// Modo de ejecución con el que se creó esta VM.
    pub fn mode(&self) -> Mode {
        match self.mode {
            ExecutionMode::Interpreter => Mode::Interpreter,
            ExecutionMode::Hybrid => Mode::Hybrid,
            ExecutionMode::Full => Mode::Full,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex(d: &[u8]) -> String {
        d.iter().map(|b| format!("{b:02x}")).collect()
    }

    /// Vector oficial de RandomX (test key 000). Requiere la caché de 256 MiB.
    #[test]
    #[ignore = "Genera la cache completa RandomX de 256 MiB"]
    fn light_engine_matches_official_vector() {
        let engine = Engine::light(b"test key 000").unwrap();
        assert!(!engine.is_full());
        assert_eq!(engine.memory_bytes(), CACHE_BYTES);
        let digest = engine.hash(b"This is a test").unwrap();
        assert_eq!(
            hex(&digest),
            "639183aae1bf4c9a35884cb46b09cad9175f04efd7684e7262a0ac1c2f0b4e3f"
        );
    }

    #[test]
    #[ignore = "Genera la cache completa RandomX de 256 MiB"]
    fn full_mode_is_rejected_on_light_engine() {
        let engine = Engine::light(b"test key 000").unwrap();
        assert!(engine.vm(Mode::Full).is_err());
    }

    #[test]
    fn zero_init_threads_is_rejected() {
        assert!(Engine::full(b"test key 000", 0).is_err());
    }
}
