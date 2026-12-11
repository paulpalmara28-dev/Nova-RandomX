use crate::crypto::blake2b::blake2b_512;
use crate::randomx::chain::{ExecutionMode, execute_chain_v1_mode};
use crate::randomx::finalize::finalize_hash_v1;
use crate::randomx::full_dataset::FullDatasetV1;
use crate::randomx::light_dataset::{LightDatasetV1, native_dataset_requested};
use crate::vm::scratchpad::Scratchpad;

pub struct RandomXLightV1 {
    dataset: LightDatasetV1,
}

impl RandomXLightV1 {
    pub fn new(key: &[u8]) -> Result<Self, String> {
        Ok(Self {
            dataset: LightDatasetV1::new(key)?,
        })
    }

    pub fn hash_with_jit(&self, input: &[u8]) -> Result<[u8; 32], String> {
        self.hash_in(
            input,
            &mut Scratchpad::new(),
            ExecutionMode::jit_from_env()?,
        )
    }

    pub fn hash(&self, input: &[u8]) -> Result<[u8; 32], String> {
        self.hash_in(input, &mut Scratchpad::new(), ExecutionMode::Interpreter)
    }

    pub(crate) fn hash_in(
        &self,
        input: &[u8],
        scratchpad: &mut Scratchpad,
        mode: ExecutionMode,
    ) -> Result<[u8; 32], String> {
        if mode == ExecutionMode::Full && native_dataset_requested()? {
            return hash_v1(input, scratchpad, mode, None, self.dataset.native_reader()?);
        }
        hash_v1(input, scratchpad, mode, None, |address| {
            self.dataset.read_line(address)
        })
    }
}

pub(crate) fn hash_v1(
    input: &[u8],
    scratchpad: &mut Scratchpad,
    mode: ExecutionMode,
    full_dataset: Option<&FullDatasetV1>,
    dataset_read: impl FnMut(u64) -> Result<[u64; 8], String>,
) -> Result<[u8; 32], String> {
    let seed = blake2b_512(input);
    let mut result =
        execute_chain_v1_mode(&seed, scratchpad, 100_000, mode, full_dataset, dataset_read)?;
    finalize_hash_v1(&mut result.registers, scratchpad)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "Genera la cache completa RandomX de 256 MiB"]
    fn full_hash_smoke_test() {
        let engine = RandomXLightV1::new(b"test key 000").expect("No se pudo inicializar RandomX");

        let digest = engine
            .hash(b"This is a test")
            .expect("No se pudo calcular el hash");

        let jit_digest = engine
            .hash_with_jit(b"This is a test")
            .expect("No se pudo calcular el hash con JIT");
        assert_eq!(
            digest, jit_digest,
            "El hash JIT debe coincidir con el intérprete"
        );

        assert_eq!(
            digest,
            engine
                .hash_in(
                    b"This is a test",
                    &mut Scratchpad::new(),
                    ExecutionMode::Full
                )
                .unwrap()
        );

        let hex: String = digest.iter().map(|byte| format!("{byte:02x}")).collect();

        println!("DEEPHASH RandomX: {hex}");
        assert_eq!(
            hex,
            "639183aae1bf4c9a35884cb46b09cad9175f04efd7684e7262a0ac1c2f0b4e3f"
        );

        drop(engine);
        let other = RandomXLightV1::new(b"test key 001").unwrap();
        let digest = hash_v1(
            b"sed do eiusmod tempor incididunt ut labore et dolore magna aliqua",
            &mut Scratchpad::new(),
            ExecutionMode::Full,
            None,
            other.dataset.native_reader().unwrap(),
        )
        .unwrap();
        let hex: String = digest.iter().map(|byte| format!("{byte:02x}")).collect();
        assert_eq!(
            hex,
            "e9ff4503201c0c2cca26d285c93ae883f9b1d30c9eb240b820756f2d5a7905fc"
        );
    }
}
