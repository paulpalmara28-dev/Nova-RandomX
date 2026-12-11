use crate::vm::registers::{FpuRegister, RegisterFile};
use crate::vm::scratchpad::{SCRATCHPAD_L3_SIZE, Scratchpad};

const SCRATCHPAD_BLOCK_MASK: usize = (SCRATCHPAD_L3_SIZE - 1) & !63usize;

use super::vm::VmConfiguration;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IterationAddresses {
    pub sp_addr0: usize,
    pub sp_addr1: usize,
}

fn packed_i32_to_f64(value: u64) -> FpuRegister {
    let lo = (value as u32) as i32;
    let hi = ((value >> 32) as u32) as i32;

    FpuRegister {
        lo: lo as f64,
        hi: hi as f64,
    }
}

fn mask_exponent_mantissa(value: FpuRegister, masks: [u64; 2]) -> FpuRegister {
    const DYNAMIC_MANTISSA_MASK: u64 = (1u64 << 56) - 1;

    let [lo, hi] = value.bits();

    FpuRegister::from_bits(
        (lo & DYNAMIC_MANTISSA_MASK) | masks[0],
        (hi & DYNAMIC_MANTISSA_MASK) | masks[1],
    )
}

pub fn load_iteration_state(
    registers: &mut RegisterFile,
    scratchpad: &Scratchpad,
    config: &VmConfiguration,
    previous: IterationAddresses,
) -> IterationAddresses {
    let mix = registers.r[config.read_regs[0]] ^ registers.r[config.read_regs[1]];

    // RandomX C++ utiliza uint32_t para ambas direcciones.
    let sp_addr0 = ((previous.sp_addr0 as u32) ^ (mix as u32)) as usize & SCRATCHPAD_BLOCK_MASK;

    let sp_addr1 =
        ((previous.sp_addr1 as u32) ^ ((mix >> 32) as u32)) as usize & SCRATCHPAD_BLOCK_MASK;

    for i in 0..8 {
        registers.r[i] ^= scratchpad.read_u64(sp_addr0 + 8 * i);
    }

    for i in 0..4 {
        let value = scratchpad.read_u64(sp_addr1 + 8 * i);
        registers.f[i] = packed_i32_to_f64(value);
    }

    for i in 0..4 {
        let value = scratchpad.read_u64(sp_addr1 + 8 * (i + 4));

        registers.e[i] = mask_exponent_mantissa(packed_i32_to_f64(value), config.e_masks);
    }

    IterationAddresses { sp_addr0, sp_addr1 }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::randomx::vm::initialize_vm;

    #[test]
    fn signed_packed_conversion() {
        let value = 0x80000000_ffffffffu64;
        let result = packed_i32_to_f64(value);

        assert_eq!(result.lo, -1.0);
        assert_eq!(result.hi, -2147483648.0);
    }

    #[test]
    fn zero_scratchpad_loads_zero_integers() {
        let entropy = [0u64; 16];
        let mut registers = RegisterFile::new();
        let config = initialize_vm(&entropy, &mut registers);

        let scratchpad = Scratchpad::new();

        let addresses = load_iteration_state(
            &mut registers,
            &scratchpad,
            &config,
            IterationAddresses::default(),
        );

        assert_eq!(addresses.sp_addr0, 0);
        assert_eq!(addresses.sp_addr1, 0);
        assert_eq!(registers.r, [0; 8]);

        for register in registers.f {
            assert_eq!(register.bits(), [0, 0]);
        }
    }

    #[test]
    fn integer_registers_are_xored_with_scratchpad() {
        let entropy = [0u64; 16];
        let mut registers = RegisterFile::new();
        let config = initialize_vm(&entropy, &mut registers);

        let mut scratchpad = Scratchpad::new();

        registers.r[0] = 0x1234;
        registers.r[2] = 0x1234;

        for i in 0..8 {
            scratchpad.write_u64(i * 8, (i as u64) + 100);
        }

        let addresses = load_iteration_state(
            &mut registers,
            &scratchpad,
            &config,
            IterationAddresses::default(),
        );

        assert_eq!(addresses.sp_addr0, 0);
        assert_eq!(addresses.sp_addr1, 0);

        assert_eq!(registers.r[0], 0x1234 ^ 100);
        assert_eq!(registers.r[2], 0x1234 ^ 102);
        assert_eq!(registers.r[1], 101);

        for i in 3..8 {
            assert_eq!(registers.r[i], (i as u64) + 100);
        }
    }

    #[test]
    fn addresses_are_aligned_and_bounded() {
        let entropy = [0u64; 16];
        let mut registers = RegisterFile::new();
        let config = initialize_vm(&entropy, &mut registers);

        let scratchpad = Scratchpad::new();

        registers.r[0] = u64::MAX;

        let addresses = load_iteration_state(
            &mut registers,
            &scratchpad,
            &config,
            IterationAddresses::default(),
        );

        assert_eq!(addresses.sp_addr0 % 8, 0);
        assert_eq!(addresses.sp_addr1 % 8, 0);

        assert!(addresses.sp_addr0 <= SCRATCHPAD_BLOCK_MASK);
        assert!(addresses.sp_addr1 <= SCRATCHPAD_BLOCK_MASK);
    }
}

// DEEPHASH v0.78 — Finalización de una iteración RandomX V1.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IterationMemoryState {
    pub ma: u32,
    pub mx: u32,
}

impl From<&VmConfiguration> for IterationMemoryState {
    fn from(config: &VmConfiguration) -> Self {
        Self {
            ma: config.ma,
            mx: config.mx,
        }
    }
}

pub fn finish_iteration_v1<F>(
    registers: &mut RegisterFile,
    scratchpad: &mut Scratchpad,
    config: &VmConfiguration,
    memory: &mut IterationMemoryState,
    addresses: IterationAddresses,
    mut dataset_read: F,
) -> Result<(), String>
where
    F: FnMut(u64) -> Result<[u64; 8], String>,
{
    const CACHE_LINE_ALIGN_MASK: u64 = 0x7fffffc0;

    // Dirección de lectura del dataset.
    let read_address = config.dataset_offset + ((memory.ma as u64) & CACHE_LINE_ALIGN_MASK);

    // Actualizar MX con los registros de dirección.
    memory.mx ^= (registers.r[config.read_regs[2]] ^ registers.r[config.read_regs[3]]) as u32;

    // Leer una línea de 64 bytes del dataset.
    let dataset_line = dataset_read(read_address)?;

    for i in 0..8 {
        registers.r[i] ^= dataset_line[i];
    }

    // Intercambiar MA y MX según la semántica de RandomX.
    std::mem::swap(&mut memory.ma, &mut memory.mx);

    // Escribir los ocho registros enteros.
    for i in 0..8 {
        scratchpad.write_u64(addresses.sp_addr1 + i * 8, registers.r[i]);
    }

    // V1: actualizar F = F XOR E, igual que RandomX C++.
    for i in 0..4 {
        let f = registers.f[i].bits();
        let e = registers.e[i].bits();

        let lo = f[0] ^ e[0];
        let hi = f[1] ^ e[1];

        registers.f[i] = FpuRegister::from_bits(lo, hi);

        scratchpad.write_u64(addresses.sp_addr0 + i * 16, lo);
        scratchpad.write_u64(addresses.sp_addr0 + i * 16 + 8, hi);
    }

    Ok(())
}

#[cfg(test)]
mod iteration_finish_tests {
    use super::*;
    use crate::randomx::vm::initialize_vm;

    #[test]
    fn finishes_iteration_with_zero_dataset() {
        let entropy = [0u64; 16];
        let mut registers = RegisterFile::new();
        let config = initialize_vm(&entropy, &mut registers);

        let mut memory = IterationMemoryState::from(&config);
        let mut scratchpad = Scratchpad::new();

        registers.r[0] = 100;
        registers.r[1] = 200;

        let addresses = IterationAddresses {
            sp_addr0: 64,
            sp_addr1: 128,
        };

        finish_iteration_v1(
            &mut registers,
            &mut scratchpad,
            &config,
            &mut memory,
            addresses,
            |_| Ok([0; 8]),
        )
        .unwrap();

        assert_eq!(registers.r[0], 100);
        assert_eq!(registers.r[1], 200);

        assert_eq!(scratchpad.read_u64(128), 100);
        assert_eq!(scratchpad.read_u64(136), 200);
    }

    #[test]
    fn dataset_is_xored_into_registers() {
        let entropy = [0u64; 16];
        let mut registers = RegisterFile::new();
        let config = initialize_vm(&entropy, &mut registers);

        let mut memory = IterationMemoryState::from(&config);
        let mut scratchpad = Scratchpad::new();

        let addresses = IterationAddresses {
            sp_addr0: 64,
            sp_addr1: 128,
        };

        finish_iteration_v1(
            &mut registers,
            &mut scratchpad,
            &config,
            &mut memory,
            addresses,
            |_| Ok([42; 8]),
        )
        .unwrap();

        assert_eq!(registers.r, [42; 8]);

        for i in 0..8 {
            assert_eq!(scratchpad.read_u64(128 + i * 8), 42);
        }
    }

    #[test]
    fn memory_state_swaps_after_iteration() {
        let entropy = [0u64; 16];
        let mut registers = RegisterFile::new();
        let config = initialize_vm(&entropy, &mut registers);

        let mut memory = IterationMemoryState {
            ma: 0x1234,
            mx: 0x5678,
        };

        let mut scratchpad = Scratchpad::new();

        let addresses = IterationAddresses {
            sp_addr0: 64,
            sp_addr1: 128,
        };

        finish_iteration_v1(
            &mut registers,
            &mut scratchpad,
            &config,
            &mut memory,
            addresses,
            |_| Ok([0; 8]),
        )
        .unwrap();

        assert_eq!(memory.ma, 0x5678);
        assert_eq!(memory.mx, 0x1234);
    }
}

#[cfg(test)]
mod memory_width_tests {
    use super::*;
    use crate::randomx::vm::initialize_vm;

    #[test]
    fn memory_addresses_use_32_bits() {
        let mut registers = RegisterFile::new();
        let config = initialize_vm(&[0; 16], &mut registers);

        let mut memory = IterationMemoryState {
            ma: 0x12345678,
            mx: 0x87654321,
        };

        registers.r[config.read_regs[2]] = 0x1_0000_0000;

        let mut scratchpad = Scratchpad::new();

        finish_iteration_v1(
            &mut registers,
            &mut scratchpad,
            &config,
            &mut memory,
            IterationAddresses {
                sp_addr0: 64,
                sp_addr1: 128,
            },
            |_| Ok([0; 8]),
        )
        .unwrap();

        assert_eq!(memory.ma, 0x87654321);
        assert_eq!(memory.mx, 0x12345678);
    }
}

// DEEPHASH v0.80 — Integración de una iteración RandomX V1.

fn execute_iteration_with_rounding_v1<F>(
    program: &crate::vm::program::VmProgram,
    compiled: &[crate::vm::compiler::CompiledInstruction],
    registers: &mut RegisterFile,
    scratchpad: &mut Scratchpad,
    config: &VmConfiguration,
    memory: &mut IterationMemoryState,
    address_seeds: IterationAddresses,
    max_steps: usize,
    initial_rounding_mode: u32,
    jit: Option<&crate::vm::jit::runtime::JitRuntime>,
    prevalidated: bool,
    dataset_read: F,
) -> Result<crate::vm::interpreter::ExecutionStats, String>
where
    F: FnMut(u64) -> Result<[u64; 8], String>,
{
    let addresses = load_iteration_state(registers, scratchpad, config, address_seeds);

    if std::env::var("DEEPHASH_TRACE").as_deref() == Ok("1") {
        static PRE_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

        if PRE_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) == 0 {
            for (i, value) in registers.r.iter().enumerate() {
                eprintln!("RUST_PRE_R{i}={value:016x}");
            }
            eprintln!("RUST_PRE_SP0={}", addresses.sp_addr0);
            eprintln!("RUST_PRE_SP1={}", addresses.sp_addr1);
        }
    }

    let stats = if prevalidated {
        crate::vm::interpreter::execute_compiled_program_prevalidated(
            program,
            compiled,
            registers,
            scratchpad,
            max_steps,
            initial_rounding_mode,
            jit,
        )?
    } else {
        crate::vm::interpreter::execute_compiled_program_with_jit(
            program,
            compiled,
            registers,
            scratchpad,
            max_steps,
            initial_rounding_mode,
            jit,
        )?
    };

    if std::env::var("DEEPHASH_TRACE").as_deref() == Ok("1") {
        static TRACE_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

        if TRACE_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) == 0 {
            eprintln!("TRACE_R_AFTER_BYTECODE={:016x?}", registers.r);

            for (i, reg) in registers.f.iter().enumerate() {
                eprintln!("TRACE_F{i}={:016x?}", reg.bits());
            }

            for (i, reg) in registers.e.iter().enumerate() {
                eprintln!("TRACE_E{i}={:016x?}", reg.bits());
            }
        }
    }

    finish_iteration_v1(
        registers,
        scratchpad,
        config,
        memory,
        addresses,
        dataset_read,
    )?;

    Ok(stats)
}

pub fn execute_iteration_v1<F>(
    program: &crate::vm::program::VmProgram,
    compiled: &[crate::vm::compiler::CompiledInstruction],
    registers: &mut RegisterFile,
    scratchpad: &mut Scratchpad,
    config: &VmConfiguration,
    memory: &mut IterationMemoryState,
    address_seeds: IterationAddresses,
    max_steps: usize,
    dataset_read: F,
) -> Result<crate::vm::interpreter::ExecutionStats, String>
where
    F: FnMut(u64) -> Result<[u64; 8], String>,
{
    execute_iteration_with_rounding_v1(
        program,
        compiled,
        registers,
        scratchpad,
        config,
        memory,
        address_seeds,
        max_steps,
        0,
        None,
        false,
        dataset_read,
    )
}

#[cfg(test)]
mod iteration_integration_tests {
    use super::*;
    use crate::vm::compiler::compile_program;
    use crate::vm::instruction::VmInstruction;
    use crate::vm::program::{ProgramVersion, VmProgram};

    #[test]
    fn executes_complete_v1_iteration() {
        // Programa de 256 instrucciones ISWAP_R.
        // Intercambiar un registro consigo mismo no cambia su valor.
        let instructions = vec![
            VmInstruction {
                opcode: 116,
                dst: 0,
                src: 0,
                modifier: 0,
                immediate: 0,
            };
            256
        ];

        let program = VmProgram {
            version: ProgramVersion::V1,
            entropy: [0; 16],
            instructions,
        };

        let compiled = compile_program(&program.instructions).unwrap();

        let mut registers = RegisterFile::new();
        let config = crate::randomx::vm::initialize_vm(&program.entropy, &mut registers);

        let mut scratchpad = Scratchpad::new();
        let mut memory = IterationMemoryState::from(&config);

        // Configurar registros para que la mezcla de direcciones sea cero.
        registers.r[0] = 0x1234;
        registers.r[2] = 0x1234;

        // Datos de entrada en el scratchpad.
        for i in 0..8 {
            scratchpad.write_u64(i * 8, 100 + i as u64);
        }

        let stats = execute_iteration_v1(
            &program,
            &compiled,
            &mut registers,
            &mut scratchpad,
            &config,
            &mut memory,
            IterationAddresses {
                sp_addr0: 0,
                sp_addr1: 64,
            },
            1000,
            |_| Ok([42; 8]),
        )
        .unwrap();

        // Deben ejecutarse las 256 instrucciones.
        assert_eq!(stats.instructions_executed, 256);
        assert_eq!(stats.branches_taken, 0);

        // El dataset debe combinarse con los registros.
        assert_eq!(registers.r[0], (0x1234 ^ 100) ^ 42);
        assert_eq!(registers.r[1], 101 ^ 42);
        assert_eq!(registers.r[2], (0x1234 ^ 102) ^ 42);

        for i in 3..8 {
            assert_eq!(registers.r[i], (100 + i as u64) ^ 42);
        }

        // Los registros finales deben escribirse en el scratchpad.
        for i in 0..8 {
            assert_eq!(scratchpad.read_u64(64 + i * 8), registers.r[i]);
        }
    }
}

// DEEPHASH v0.81 — Bucle de iteraciones RandomX V1.

pub const RANDOMX_V1_ITERATIONS: usize = 2048;

pub fn execute_iterations_with_rounding_v1_with_jit<F>(
    program: &crate::vm::program::VmProgram,
    compiled: &[crate::vm::compiler::CompiledInstruction],
    registers: &mut RegisterFile,
    scratchpad: &mut Scratchpad,
    config: &VmConfiguration,
    max_steps_per_iteration: usize,
    initial_rounding_mode: u32,
    jit: Option<&crate::vm::jit::runtime::JitRuntime>,
    dataset_read: F,
) -> Result<(IterationMemoryState, u32), String>
where
    F: FnMut(u64) -> Result<[u64; 8], String>,
{
    execute_iterations_v1_using(
        program,
        compiled,
        registers,
        scratchpad,
        config,
        max_steps_per_iteration,
        initial_rounding_mode,
        jit,
        None,
        dataset_read,
    )
}

pub(crate) fn execute_iterations_v1_using<F>(
    program: &crate::vm::program::VmProgram,
    compiled: &[crate::vm::compiler::CompiledInstruction],
    registers: &mut RegisterFile,
    scratchpad: &mut Scratchpad,
    config: &VmConfiguration,
    max_steps_per_iteration: usize,
    initial_rounding_mode: u32,
    jit: Option<&crate::vm::jit::runtime::JitRuntime>,
    full: Option<&crate::vm::jit::full::FullProgram>,
    mut dataset_read: F,
) -> Result<(IterationMemoryState, u32), String>
where
    F: FnMut(u64) -> Result<[u64; 8], String>,
{
    let mut memory = IterationMemoryState::from(config);
    if initial_rounding_mode > 3 {
        return Err("Modo de redondeo invalido".into());
    }

    // Validar una sola vez antes de reutilizar el JIT.
    // El programa y el bytecode permanecen prestados
    // inmutablemente durante todas las iteraciones.
    if let Some(runtime) = jit {
        if program.instructions.len() != program.version.instruction_count()
            || compiled.len() != program.instructions.len()
        {
            return Err("Cantidad de instrucciones incorrecta".into());
        }

        let program_matches_compiled =
            program
                .instructions
                .iter()
                .zip(compiled.iter())
                .all(|(a, b)| {
                    let b = &b.instruction;
                    a.opcode == b.opcode
                        && a.dst == b.dst
                        && a.src == b.src
                        && a.modifier == b.modifier
                        && a.immediate == b.immediate
                });

        if !program_matches_compiled {
            return Err("Programa original incompatible con bytecode compilado".into());
        }

        if !runtime.matches_program(compiled) {
            return Err("JIT Runtime incompatible con el programa compilado".into());
        }
    }

    let mut rounding_mode = initial_rounding_mode;

    for iteration in 0..RANDOMX_V1_ITERATIONS {
        let address_seeds = if iteration == 0 {
            IterationAddresses {
                sp_addr0: memory.mx as usize,
                sp_addr1: memory.ma as usize,
            }
        } else {
            IterationAddresses::default()
        };

        if let Some(full) = full {
            let addresses = load_iteration_state(registers, scratchpad, config, address_seeds);
            rounding_mode = full.run(registers, scratchpad, rounding_mode);
            finish_iteration_v1(
                registers,
                scratchpad,
                config,
                &mut memory,
                addresses,
                &mut dataset_read,
            )?;
            continue;
        }

        let stats = execute_iteration_with_rounding_v1(
            program,
            compiled,
            registers,
            scratchpad,
            config,
            &mut memory,
            address_seeds,
            max_steps_per_iteration,
            rounding_mode,
            jit,
            jit.is_some(),
            &mut dataset_read,
        )?;

        rounding_mode = stats.final_rounding_mode;
    }

    Ok((memory, rounding_mode))
}

pub fn execute_iterations_with_rounding_v1<F>(
    program: &crate::vm::program::VmProgram,
    compiled: &[crate::vm::compiler::CompiledInstruction],
    registers: &mut RegisterFile,
    scratchpad: &mut Scratchpad,
    config: &VmConfiguration,
    max_steps_per_iteration: usize,
    initial_rounding_mode: u32,
    dataset_read: F,
) -> Result<(IterationMemoryState, u32), String>
where
    F: FnMut(u64) -> Result<[u64; 8], String>,
{
    execute_iterations_with_rounding_v1_with_jit(
        program,
        compiled,
        registers,
        scratchpad,
        config,
        max_steps_per_iteration,
        initial_rounding_mode,
        None,
        dataset_read,
    )
}

pub fn execute_iterations_v1<F>(
    program: &crate::vm::program::VmProgram,
    compiled: &[crate::vm::compiler::CompiledInstruction],
    registers: &mut RegisterFile,
    scratchpad: &mut Scratchpad,
    config: &VmConfiguration,
    max_steps_per_iteration: usize,
    dataset_read: F,
) -> Result<IterationMemoryState, String>
where
    F: FnMut(u64) -> Result<[u64; 8], String>,
{
    let (memory, _) = execute_iterations_with_rounding_v1(
        program,
        compiled,
        registers,
        scratchpad,
        config,
        max_steps_per_iteration,
        0,
        dataset_read,
    )?;

    Ok(memory)
}

#[cfg(test)]
mod iteration_loop_tests {
    use super::*;
    use crate::vm::compiler::compile_program;
    use crate::vm::instruction::VmInstruction;
    use crate::vm::program::{ProgramVersion, VmProgram};

    #[test]
    fn executes_2048_iterations() {
        let program = VmProgram {
            version: ProgramVersion::V1,
            entropy: [0; 16],
            instructions: vec![
                VmInstruction {
                    opcode: 116,
                    dst: 0,
                    src: 0,
                    modifier: 0,
                    immediate: 0,
                };
                256
            ],
        };

        let compiled = compile_program(&program.instructions).unwrap();

        let mut registers = RegisterFile::new();
        let config = crate::randomx::vm::initialize_vm(&program.entropy, &mut registers);

        let mut scratchpad = Scratchpad::new();
        let mut dataset_reads = 0usize;

        let memory = execute_iterations_v1(
            &program,
            &compiled,
            &mut registers,
            &mut scratchpad,
            &config,
            1000,
            |_| {
                dataset_reads += 1;
                Ok([42; 8])
            },
        )
        .unwrap();

        assert_eq!(dataset_reads, RANDOMX_V1_ITERATIONS);

        println!("Iteraciones: {}", RANDOMX_V1_ITERATIONS);
        println!("Lecturas dataset: {}", dataset_reads);
        println!("MA final: {:#010x}", memory.ma);
        println!("MX final: {:#010x}", memory.mx);
    }
}

#[cfg(test)]
mod fpu_finalization_tests {
    use super::*;
    use crate::randomx::vm::initialize_vm;

    #[test]
    fn finish_iteration_updates_fpu_registers() {
        let mut registers = RegisterFile::new();
        let config = initialize_vm(&[0; 16], &mut registers);

        let original_f = [0x3ff0000000000000u64, 0x4000000000000000u64];

        let original_e = [0x0010000000000000u64, 0x0020000000000000u64];

        registers.f[0] = FpuRegister::from_bits(original_f[0], original_f[1]);

        registers.e[0] = FpuRegister::from_bits(original_e[0], original_e[1]);

        let mut scratchpad = Scratchpad::new();
        let mut memory = IterationMemoryState::from(&config);

        finish_iteration_v1(
            &mut registers,
            &mut scratchpad,
            &config,
            &mut memory,
            IterationAddresses {
                sp_addr0: 0,
                sp_addr1: 64,
            },
            |_| Ok([0; 8]),
        )
        .unwrap();

        let expected = [original_f[0] ^ original_e[0], original_f[1] ^ original_e[1]];

        assert_eq!(registers.f[0].bits(), expected);
        assert_eq!(scratchpad.read_u64(0), expected[0]);
        assert_eq!(scratchpad.read_u64(8), expected[1]);
    }
}

#[cfg(test)]
mod rounding_persistence_tests {
    use super::*;
    use crate::vm::compiler::compile_program;
    use crate::vm::instruction::VmInstruction;
    use crate::vm::opcodes::{VmOpcode, decode_opcode};
    use crate::vm::program::{ProgramVersion, VmProgram};

    #[test]
    fn rounding_mode_is_preserved_between_iterations() {
        let cfround_opcode = (0u16..=255)
            .find(|&opcode| decode_opcode(opcode as u8) == VmOpcode::Cfround)
            .expect("No existe opcode CFROUND");

        println!("CFROUND opcode real: {}", cfround_opcode);

        let instructions = vec![
            VmInstruction {
                opcode: 116,
                dst: 0,
                src: 0,
                modifier: 0,
                immediate: 0,
            };
            256
        ];

        // Este programa no contiene CFROUND.
        assert!(
            instructions
                .iter()
                .all(|instruction| { decode_opcode(instruction.opcode) != VmOpcode::Cfround })
        );

        let program = VmProgram {
            version: ProgramVersion::V1,
            entropy: [0; 16],
            instructions,
        };

        let compiled = compile_program(&program.instructions).unwrap();

        let mut registers = RegisterFile::new();
        let config = crate::randomx::vm::initialize_vm(&program.entropy, &mut registers);

        let mut scratchpad = Scratchpad::new();
        let mut memory = IterationMemoryState::from(&config);

        let first = execute_iteration_with_rounding_v1(
            &program,
            &compiled,
            &mut registers,
            &mut scratchpad,
            &config,
            &mut memory,
            IterationAddresses::default(),
            1000,
            2,
            None,
            false,
            |_| Ok([0; 8]),
        )
        .unwrap();

        assert_eq!(first.final_rounding_mode, 2);

        let second = execute_iteration_with_rounding_v1(
            &program,
            &compiled,
            &mut registers,
            &mut scratchpad,
            &config,
            &mut memory,
            IterationAddresses::default(),
            1000,
            first.final_rounding_mode,
            None,
            false,
            |_| Ok([0; 8]),
        )
        .unwrap();

        assert_eq!(second.final_rounding_mode, 2);

        println!(
            "Persistencia verificada: inicial=2, primera={}, segunda={}",
            first.final_rounding_mode, second.final_rounding_mode
        );
    }
}
