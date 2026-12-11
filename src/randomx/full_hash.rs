use crate::randomx::chain::ExecutionMode;
use crate::randomx::full_dataset::{DATASET_TOTAL_ITEMS, FullDatasetV1};
use crate::randomx::hash::hash_v1;
use crate::randomx::light_dataset::{LightDatasetV1, native_dataset_requested};
use crate::vm::scratchpad::Scratchpad;

pub struct RandomXFullV1 {
    dataset: FullDatasetV1,
}

impl RandomXFullV1 {
    pub fn new(key: &[u8], threads: usize) -> Result<Self, String> {
        let light = LightDatasetV1::new(key)?;
        let dataset = if native_dataset_requested()? {
            FullDatasetV1::generate_parallel(DATASET_TOTAL_ITEMS, threads, light.native_reader()?)?
        } else {
            FullDatasetV1::generate_prefix_parallel(&light, DATASET_TOTAL_ITEMS, threads)?
        };
        Ok(Self { dataset })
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

    /// Bytes del dataset residente, incluido el margen de alineación si existe.
    pub fn dataset_bytes(&self) -> usize {
        self.dataset.allocated_bytes()
    }

    pub(crate) fn hash_in(
        &self,
        input: &[u8],
        scratchpad: &mut Scratchpad,
        mode: ExecutionMode,
    ) -> Result<[u8; 32], String> {
        hash_v1(input, scratchpad, mode, Some(&self.dataset), |address| {
            self.dataset.read_line(address)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "Genera el dataset completo de 2080 MiB"]
    fn full_mode_official_vector() {
        let start = std::time::Instant::now();

        println!("Generando dataset completo con 6 hilos...");

        let engine = RandomXFullV1::new(b"test key 000", 6).expect("Error al generar dataset");

        println!(
            "Dataset generado en {:.2} segundos",
            start.elapsed().as_secs_f64()
        );

        let start = std::time::Instant::now();

        let digest = engine
            .hash(b"This is a test")
            .expect("Error al calcular hash");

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

        println!("Hash Full Mode: {hex}");
        println!(
            "Tiempo de hashing: {:.4} segundos",
            start.elapsed().as_secs_f64()
        );

        assert_eq!(
            hex,
            "639183aae1bf4c9a35884cb46b09cad9175f04efd7684e7262a0ac1c2f0b4e3f"
        );

        let seed = crate::crypto::blake2b::blake2b_512(b"This is a test");
        let run_chain = |mode, scratchpad: &mut Scratchpad| {
            crate::randomx::chain::execute_chain_v1_mode(
                &seed,
                scratchpad,
                100_000,
                mode,
                Some(&engine.dataset),
                |address| engine.dataset.read_line(address),
            )
            .unwrap()
        };
        let mut interpreted_scratch = Scratchpad::new();
        let mut native_scratch = Scratchpad::new();
        let interpreted = run_chain(ExecutionMode::Interpreter, &mut interpreted_scratch);
        let native = run_chain(ExecutionMode::Full, &mut native_scratch);
        assert_eq!(native.final_rounding_mode, interpreted.final_rounding_mode);
        assert_eq!(native.registers.r, interpreted.registers.r);
        for (actual, expected) in native
            .registers
            .f
            .into_iter()
            .chain(native.registers.e)
            .chain(native.registers.a)
            .zip(
                interpreted
                    .registers
                    .f
                    .into_iter()
                    .chain(interpreted.registers.e)
                    .chain(interpreted.registers.a),
            )
        {
            assert_eq!(actual.bits(), expected.bits());
        }
        assert!(native_scratch.as_bytes() == interpreted_scratch.as_bytes());
    }
}
