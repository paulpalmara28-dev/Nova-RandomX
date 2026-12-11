use crate::randomx::full_dataset::FullDatasetV1;
use crate::randomx::iteration::execute_iterations_v1_using;
use crate::randomx::program_chain::{
    RANDOMX_V1_PROGRAM_COUNT, generate_program_v1, next_program_seed_v1,
};
use crate::randomx::scratchpad_init::initialize_scratchpad_with_state_v1;
use crate::randomx::vm::initialize_vm;
use crate::vm::compiler::compile_program;
use crate::vm::jit::full::{FullLoop, FullProgram};
use crate::vm::jit::runtime::JitRuntime;
use crate::vm::registers::RegisterFile;
use crate::vm::scratchpad::Scratchpad;

pub struct ChainResult {
    pub registers: RegisterFile,
    pub final_rounding_mode: u32,
    pub programs_executed: usize,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum ExecutionMode {
    Interpreter,
    Hybrid,
    Full,
}

impl ExecutionMode {
    pub(crate) fn jit_from_env() -> Result<Self, String> {
        match std::env::var("DEEPHASH_JIT_MODE") {
            Err(std::env::VarError::NotPresent) => Ok(Self::Hybrid),
            Ok(mode) if mode == "hybrid" => Ok(Self::Hybrid),
            Ok(mode) if mode == "full" => Ok(Self::Full),
            _ => Err("DEEPHASH_JIT_MODE debe ser hybrid o full".into()),
        }
    }

    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Interpreter => "interpreter",
            Self::Hybrid => "hybrid",
            Self::Full => "full",
        }
    }
}

pub fn execute_chain_v1_with_jit<F>(
    initial_seed: &[u8; 64],
    scratchpad: &mut Scratchpad,
    max_steps_per_iteration: usize,
    enable_jit: bool,
    dataset_read: F,
) -> Result<ChainResult, String>
where
    F: FnMut(u64) -> Result<[u64; 8], String>,
{
    let mode = if enable_jit {
        ExecutionMode::jit_from_env()?
    } else {
        ExecutionMode::Interpreter
    };
    execute_chain_v1_mode(
        initial_seed,
        scratchpad,
        max_steps_per_iteration,
        mode,
        None,
        dataset_read,
    )
}

pub(crate) fn execute_chain_v1_mode<F>(
    initial_seed: &[u8; 64],
    scratchpad: &mut Scratchpad,
    max_steps_per_iteration: usize,
    mode: ExecutionMode,
    full_dataset: Option<&FullDatasetV1>,
    mut dataset_read: F,
) -> Result<ChainResult, String>
where
    F: FnMut(u64) -> Result<[u64; 8], String>,
{
    // RandomX inicializa el scratchpad una vez antes de los 8 programas.
    let mut seed = initialize_scratchpad_with_state_v1(initial_seed, scratchpad)?;
    let mut rounding_mode = 0u32;
    let mut final_registers = RegisterFile::new();
    let timing = std::env::var("DEEPHASH_JIT_TIMING").as_deref() == Ok("1");
    let full_dataset = full_dataset.filter(|_| {
        mode == ExecutionMode::Full && std::env::var("DEEPHASH_JIT_RUST_LOOP").as_deref() != Ok("1")
    });

    for index in 0..RANDOMX_V1_PROGRAM_COUNT {
        let program = generate_program_v1(&seed)?;
        let mut registers = RegisterFile::new();

        if index == 0 && std::env::var("DEEPHASH_TRACE").as_deref() == Ok("1") {
            for (i, value) in program.entropy.iter().enumerate() {
                eprintln!("RUST_ENTROPY_{i}={value:016x}");
            }
        }

        let config = initialize_vm(&program.entropy, &mut registers);

        if index == 0 && std::env::var("DEEPHASH_TRACE").as_deref() == Ok("1") {
            eprintln!("RUST_CONFIG_MA={}", config.ma);
            eprintln!("RUST_CONFIG_MX={}", config.mx);
            eprintln!("RUST_CONFIG_READ={:?}", config.read_regs);
            eprintln!("RUST_CONFIG_OFFSET={}", config.dataset_offset);
            eprintln!("RUST_CONFIG_MASKS={:016x?}", config.e_masks);
        }

        let compiled = compile_program(&program.instructions)?;

        let compile_start = timing.then(std::time::Instant::now);
        let jit = (mode == ExecutionMode::Hybrid)
            .then(|| JitRuntime::new(&compiled))
            .transpose()?;
        // A branch can repeat its region at most twice, and branch regions do
        // not overlap. Use the interpreter to enforce deliberately smaller budgets.
        let native = mode == ExecutionMode::Full && max_steps_per_iteration >= 3 * compiled.len();
        let native_loop = full_dataset
            .filter(|_| native)
            .map(|dataset| FullLoop::new(&compiled, &config).map(|runtime| (runtime, dataset)))
            .transpose()?;
        let full = (native && native_loop.is_none())
            .then(|| FullProgram::new(&compiled, config.e_masks))
            .transpose()?;
        let active_mode = if native || jit.is_some() {
            mode
        } else {
            ExecutionMode::Interpreter
        };
        if let Some(start) = compile_start.filter(|_| active_mode != ExecutionMode::Interpreter) {
            let blocks = jit.as_ref().map_or(1, JitRuntime::block_count);
            eprintln!(
                "JIT_COMPILE program={} mode={} blocks={blocks} ms={:.3}",
                index + 1,
                active_mode.label(),
                start.elapsed().as_secs_f64() * 1000.0
            );
        }

        let iteration_start = timing.then(std::time::Instant::now);

        let final_mode = if let Some((runtime, dataset)) = &native_loop {
            runtime.run(&mut registers, scratchpad, rounding_mode, dataset.lines())
        } else {
            execute_iterations_v1_using(
                &program,
                &compiled,
                &mut registers,
                scratchpad,
                &config,
                max_steps_per_iteration,
                rounding_mode,
                jit.as_ref(),
                full.as_ref(),
                &mut dataset_read,
            )?
            .1
        };

        if let Some(start) = iteration_start {
            eprintln!(
                "ITERATION_EXEC program={} mode={} ms={:.3}",
                index + 1,
                active_mode.label(),
                start.elapsed().as_secs_f64() * 1000.0
            );
        }

        rounding_mode = final_mode;

        if index + 1 < RANDOMX_V1_PROGRAM_COUNT {
            seed = next_program_seed_v1(&registers);
        }

        final_registers = registers;
    }

    Ok(ChainResult {
        registers: final_registers,
        final_rounding_mode: rounding_mode,
        programs_executed: RANDOMX_V1_PROGRAM_COUNT,
    })
}

pub fn execute_chain_v1<F>(
    initial_seed: &[u8; 64],
    scratchpad: &mut Scratchpad,
    max_steps_per_iteration: usize,
    dataset_read: F,
) -> Result<ChainResult, String>
where
    F: FnMut(u64) -> Result<[u64; 8], String>,
{
    execute_chain_v1_with_jit(
        initial_seed,
        scratchpad,
        max_steps_per_iteration,
        false,
        dataset_read,
    )
}

#[cfg(test)]
mod chain_integration_tests {
    use super::*;

    #[test]
    fn executes_eight_programs_with_shared_scratchpad() {
        let seed = [0x42u8; 64];
        let mut scratchpad = Scratchpad::new();
        let mut dataset_reads = 0usize;

        let result = execute_chain_v1(&seed, &mut scratchpad, 100_000, |_address| {
            dataset_reads += 1;
            Ok([0u64; 8])
        })
        .expect("La cadena RandomX V1 debe ejecutarse");

        assert_eq!(result.programs_executed, 8);
        assert_eq!(dataset_reads, 8 * 2048);
        assert!(result.final_rounding_mode <= 3);

        println!("Programas ejecutados: {}", result.programs_executed);
        println!("Lecturas de dataset: {}", dataset_reads);
        println!("Redondeo final: {}", result.final_rounding_mode);
    }
}

// DEEPHASH — Comparación de cadena completa: intérprete vs JIT.
#[cfg(test)]
mod jit_chain_differential_tests {
    use super::*;

    #[test]
    fn jit_matches_interpreter_full_chain() {
        let seed = [0x42u8; 64];

        let mut scratchpad_interpreter = Scratchpad::new();
        let mut scratchpad_jit = Scratchpad::new();

        let expected = execute_chain_v1(&seed, &mut scratchpad_interpreter, 100_000, |_| {
            Ok([0u64; 8])
        })
        .expect("El intérprete debe completar la cadena");

        let actual =
            execute_chain_v1_with_jit(&seed, &mut scratchpad_jit, 100_000, true, |_| Ok([0u64; 8]))
                .expect("El JIT debe completar la cadena");

        assert_eq!(expected.programs_executed, 8);
        assert_eq!(actual.programs_executed, 8);

        assert_eq!(
            expected.final_rounding_mode, actual.final_rounding_mode,
            "Diferencia en modo de redondeo"
        );

        assert_eq!(
            expected.registers.r, actual.registers.r,
            "Diferencia en registros enteros"
        );

        for i in 0..4 {
            assert_eq!(
                expected.registers.f[i].bits(),
                actual.registers.f[i].bits(),
                "Diferencia en FPU F[{i}]"
            );
            assert_eq!(
                expected.registers.e[i].bits(),
                actual.registers.e[i].bits(),
                "Diferencia en FPU E[{i}]"
            );
            assert_eq!(
                expected.registers.a[i].bits(),
                actual.registers.a[i].bits(),
                "Diferencia en FPU A[{i}]"
            );
        }

        assert_eq!(
            scratchpad_interpreter.as_bytes(),
            scratchpad_jit.as_bytes(),
            "Diferencia en scratchpad"
        );

        println!("DEEPHASH JIT: 8 programas equivalentes");
        println!("DEEPHASH JIT: 16384 iteraciones equivalentes");
        println!("DEEPHASH JIT: registros, FPU y scratchpad OK");
    }
}

// DEEPHASH — Benchmark comparativo de cadena RandomX V1.
#[cfg(test)]
mod jit_chain_benchmark_tests {
    use super::*;
    use std::time::Instant;

    #[test]
    #[ignore = "Benchmark manual de rendimiento"]
    fn benchmark_interpreter_vs_jit() {
        let seed = [0x42u8; 64];

        let mut scratchpad_interpreter = Scratchpad::new();
        let start = Instant::now();

        let interpreter = execute_chain_v1(&seed, &mut scratchpad_interpreter, 100_000, |_| {
            Ok([0u64; 8])
        })
        .unwrap();

        let interpreter_time = start.elapsed();

        let mut scratchpad_jit = Scratchpad::new();
        let start = Instant::now();

        let jit =
            execute_chain_v1_with_jit(&seed, &mut scratchpad_jit, 100_000, true, |_| Ok([0u64; 8]))
                .unwrap();

        let jit_time = start.elapsed();

        assert_eq!(interpreter.registers.r, jit.registers.r);
        assert_eq!(scratchpad_interpreter.as_bytes(), scratchpad_jit.as_bytes());

        let speedup = interpreter_time.as_secs_f64() / jit_time.as_secs_f64();

        println!("\n========== DEEPHASH BENCHMARK ==========");
        println!("CPU: ejecución de una cadena RandomX V1");
        println!("Programas: 8");
        println!("Iteraciones: 16384");
        println!(
            "Intérprete: {:.3} ms",
            interpreter_time.as_secs_f64() * 1000.0
        );
        println!("JIT:        {:.3} ms", jit_time.as_secs_f64() * 1000.0);
        println!("Speedup:    {:.2}x", speedup);
        println!("========================================");
    }
}

#[cfg(test)]
mod jit_compilation_benchmark_tests {
    use super::*;
    use crate::randomx::program_chain::generate_program_v1;
    use std::time::Instant;

    #[test]
    #[ignore = "Benchmark manual de compilacion JIT"]
    fn benchmark_jit_compilation_cost() {
        let seed = [0x42u8; 64];

        let program = generate_program_v1(&seed).unwrap();
        let compiled = compile_program(&program.instructions).unwrap();

        let start = Instant::now();
        let jit = JitRuntime::new(&compiled).unwrap();
        let elapsed = start.elapsed();

        println!("\n========== JIT COMPILATION ==========");
        println!("Bloques compilados: {}", jit.block_count());
        println!("Tiempo: {:.3} ms", elapsed.as_secs_f64() * 1000.0);
        println!("=====================================");
    }
}

#[cfg(test)]
mod jit_validation_benchmark_tests {
    use super::*;
    use std::hint::black_box;
    use std::time::Instant;

    #[test]
    #[ignore = "Benchmark manual de validacion JIT"]
    fn benchmark_jit_validation_cost() {
        let seed = [0x42u8; 64];
        let program = generate_program_v1(&seed).unwrap();
        let compiled = compile_program(&program.instructions).unwrap();
        let jit = JitRuntime::new(&compiled).unwrap();

        let iterations = 16_384usize;

        let start = Instant::now();

        for _ in 0..iterations {
            assert!(black_box(jit.matches_program(black_box(&compiled))));
        }

        let elapsed = start.elapsed();

        println!("\n========== JIT VALIDATION ==========");
        println!("Validaciones: {}", iterations);
        println!("Tiempo total: {:.3} ms", elapsed.as_secs_f64() * 1000.0);
        println!(
            "Tiempo promedio: {:.3} us",
            elapsed.as_secs_f64() * 1_000_000.0 / iterations as f64
        );
        println!("====================================");
    }
}

#[cfg(test)]
mod jit_eight_program_compilation_tests {
    use super::*;
    use crate::randomx::program_chain::next_program_seed_v1;
    use crate::randomx::scratchpad_init::initialize_scratchpad_with_state_v1;
    use crate::randomx::vm::initialize_vm;
    use std::time::Instant;

    #[test]
    #[ignore = "Benchmark manual"]
    fn benchmark_eight_jit_compilations() {
        let initial_seed = [0x42u8; 64];
        let mut scratchpad = Scratchpad::new();
        let mut seed = initialize_scratchpad_with_state_v1(&initial_seed, &mut scratchpad).unwrap();

        let mut total_compile_ms = 0.0;
        let mut total_blocks = 0usize;

        println!("\n========== JIT COMPILATION COST ==========");

        for index in 0..RANDOMX_V1_PROGRAM_COUNT {
            let program = generate_program_v1(&seed).unwrap();
            let compiled = compile_program(&program.instructions).unwrap();

            let start = Instant::now();
            let jit = JitRuntime::new(&compiled).unwrap();
            let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;

            total_compile_ms += elapsed_ms;
            total_blocks += jit.block_count();

            println!(
                "Programa {}: {:.3} ms | {} bloques",
                index + 1,
                elapsed_ms,
                jit.block_count()
            );

            // Esta prueba mide compilaciones, no ejecuta la cadena.
            // La siguiente semilla es solo una entrada determinista
            // para obtener distintos programas de prueba.
            let registers = {
                let mut registers = RegisterFile::new();
                initialize_vm(&program.entropy, &mut registers);
                registers
            };
            seed = next_program_seed_v1(&registers);
        }

        println!("------------------------------------------");
        println!("Tiempo total: {:.3} ms", total_compile_ms);
        println!("Bloques totales: {}", total_blocks);
        println!("==========================================");
    }
}
