use super::compiler::{CompiledInstruction, compile_program};
use super::control::{VmVersion, execute_cbranch, execute_cfround, execute_istore};
use super::execute::{execute_integer_instruction, execute_memory_instruction};
use super::fpu::{
    execute_fdiv_m, execute_fpu_arithmetic_instruction, execute_fpu_bitwise_instruction,
    execute_fpu_extended_instruction, execute_fpu_memory_instruction, get_program_e_masks,
};
use super::opcodes::VmOpcode;
use super::program::{ProgramVersion, VmProgram};
use super::registers::RegisterFile;
use super::scratchpad::Scratchpad;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExecutionStats {
    pub instructions_executed: usize,
    pub branches_taken: usize,
    pub final_rounding_mode: u32,
}

pub fn execute_program(
    program: &VmProgram,
    registers: &mut RegisterFile,
    scratchpad: &mut Scratchpad,
    max_steps: usize,
) -> Result<ExecutionStats, String> {
    if program.instructions.len() != program.version.instruction_count() {
        return Err("Cantidad de instrucciones incorrecta".into());
    }

    let compiled = compile_program(&program.instructions)?;
    execute_compiled_program(program, &compiled, registers, scratchpad, max_steps, 0)
}

pub fn execute_compiled_program(
    program: &VmProgram,
    compiled: &[CompiledInstruction],
    registers: &mut RegisterFile,
    scratchpad: &mut Scratchpad,
    max_steps: usize,
    initial_rounding_mode: u32,
) -> Result<ExecutionStats, String> {
    execute_compiled_program_with_jit(
        program,
        compiled,
        registers,
        scratchpad,
        max_steps,
        initial_rounding_mode,
        None,
    )
}

pub fn execute_compiled_program_with_jit(
    program: &VmProgram,
    compiled: &[CompiledInstruction],
    registers: &mut RegisterFile,
    scratchpad: &mut Scratchpad,
    max_steps: usize,
    initial_rounding_mode: u32,
    jit: Option<&crate::vm::jit::runtime::JitRuntime>,
) -> Result<ExecutionStats, String> {
    if program.instructions.len() != program.version.instruction_count()
        || compiled.len() != program.instructions.len()
    {
        return Err("Cantidad de instrucciones incorrecta".into());
    }

    if initial_rounding_mode > 3 {
        return Err("Modo de redondeo invalido".into());
    }

    if let Some(runtime) = jit {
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

    execute_compiled_program_prevalidated(
        program,
        compiled,
        registers,
        scratchpad,
        max_steps,
        initial_rounding_mode,
        jit,
    )
}

// PRECONDICIÓN:
// El llamador debe haber validado:
// - longitudes de programa y bytecode
// - identidad entre programa y bytecode
// - identidad entre bytecode y runtime JIT
// - modo de redondeo
//
// No utilizar directamente con entradas no verificadas.
pub(crate) fn execute_compiled_program_prevalidated(
    program: &VmProgram,
    compiled: &[CompiledInstruction],
    registers: &mut RegisterFile,
    scratchpad: &mut Scratchpad,
    max_steps: usize,
    initial_rounding_mode: u32,
    jit: Option<&crate::vm::jit::runtime::JitRuntime>,
) -> Result<ExecutionStats, String> {
    let e_masks = get_program_e_masks(&program.entropy);

    let version = match program.version {
        ProgramVersion::V1 => VmVersion::V1,
        ProgramVersion::V2 => VmVersion::V2,
    };

    let mut pc: usize = 0;
    let mut steps = 0usize;
    let mut branches_taken = 0usize;

    // V5.6: telemetría opcional del motor híbrido.
    let coverage_enabled =
        jit.is_some() && std::env::var("DEEPHASH_JIT_COVERAGE").as_deref() == Ok("1");

    let mut jit_instructions = 0usize;
    let mut interpreted_instructions = 0usize;
    let mut jit_blocks_executed = 0usize;
    let mut rounding_mode = initial_rounding_mode;

    while pc < compiled.len() {
        if steps >= max_steps {
            return Err(format!(
                "Limite de ejecucion alcanzado: {} pasos, PC={}",
                steps, pc
            ));
        }

        // Ejecutar un bloque nativo completo cuando sea seguro.
        // Si no hay bloque o no quedan pasos suficientes,
        // continuar con el intérprete original.
        if let Some(runtime) = jit {
            if let Some(executed) =
                runtime.execute_block_with_scratchpad(pc, max_steps - steps, registers, scratchpad)
            {
                if coverage_enabled {
                    jit_instructions += executed;
                    jit_blocks_executed += 1;
                }

                steps += executed;
                pc += executed;
                continue;
            }
        }

        let compiled_instruction = compiled[pc];
        let instruction = compiled_instruction.instruction;
        let opcode = compiled_instruction.decoded_opcode;

        steps += 1;

        if coverage_enabled {
            interpreted_instructions += 1;
        }

        match opcode {
            VmOpcode::IaddRs
            | VmOpcode::IsubR
            | VmOpcode::ImulR
            | VmOpcode::ImulhR
            | VmOpcode::IsmulhR
            | VmOpcode::ImulRcp
            | VmOpcode::InegR
            | VmOpcode::IxorR
            | VmOpcode::IrorR
            | VmOpcode::IrolR
            | VmOpcode::IswapR => {
                if opcode == VmOpcode::ImulRcp {
                    if let Some(reciprocal) = compiled_instruction.reciprocal {
                        let dst = instruction.dst as usize % 8;
                        registers.r[dst] = registers.r[dst].wrapping_mul(reciprocal);
                    }
                } else {
                    execute_integer_instruction(registers, instruction)?;
                }
            }

            VmOpcode::IaddM
            | VmOpcode::IsubM
            | VmOpcode::ImulM
            | VmOpcode::ImulhM
            | VmOpcode::IsmulhM
            | VmOpcode::IxorM => {
                execute_memory_instruction(registers, instruction, scratchpad)?;
            }

            VmOpcode::FswapR | VmOpcode::FscalR => {
                execute_fpu_bitwise_instruction(registers, instruction)?;
            }

            VmOpcode::FaddR | VmOpcode::FsubR => {
                execute_fpu_arithmetic_instruction(registers, instruction, rounding_mode)?;
            }

            VmOpcode::FaddM | VmOpcode::FsubM => {
                execute_fpu_memory_instruction(registers, instruction, scratchpad, rounding_mode)?;
            }

            VmOpcode::FmulR | VmOpcode::FsqrtR => {
                execute_fpu_extended_instruction(registers, instruction, rounding_mode)?;
            }

            VmOpcode::FdivM => {
                execute_fdiv_m(registers, instruction, scratchpad, rounding_mode, e_masks)?;
            }

            VmOpcode::Cbranch => {
                let branch = compiled_instruction
                    .branch
                    .ok_or("CBRANCH sin destino compilado")?;

                if let Some(target) = execute_cbranch(registers, branch) {
                    branches_taken += 1;

                    // C++ asigna pc = target y después aplica ++pc.
                    // target = -1 significa ejecutar la instrucción 0.
                    pc = (target + 1) as usize;
                    continue;
                }
            }

            VmOpcode::Cfround => {
                execute_cfround(registers, instruction, &mut rounding_mode, version)?;
            }

            VmOpcode::Istore => {
                execute_istore(registers, instruction, scratchpad)?;
            }

            VmOpcode::Nop => {}
        }

        pc += 1;
    }

    if coverage_enabled {
        let total = jit_instructions + interpreted_instructions;
        let percentage = if total == 0 {
            0.0
        } else {
            jit_instructions as f64 * 100.0 / total as f64
        };

        eprintln!(
            "JIT_COVERAGE jit={} interpreted={} blocks={} total={} pct={:.2}",
            jit_instructions, interpreted_instructions, jit_blocks_executed, total, percentage
        );
    }

    Ok(ExecutionStats {
        instructions_executed: steps,
        branches_taken,
        final_rounding_mode: rounding_mode,
    })
}

#[cfg(test)]
mod tests {
    use super::super::instruction::VmInstruction;
    use super::*;

    fn instruction(opcode: u8, dst: u8, src: u8, immediate: u32) -> VmInstruction {
        VmInstruction {
            opcode,
            dst,
            src,
            modifier: 0,
            immediate,
        }
    }

    fn program_with_prefix(prefix: Vec<VmInstruction>) -> VmProgram {
        let mut instructions = prefix;

        // Rellenar con instrucciones que no alteran el estado
        // de los registros enteros: FSWAP_R dos veces.
        while instructions.len() < 256 {
            instructions.push(instruction(116, 0, 0, 0));
        }

        VmProgram {
            version: ProgramVersion::V1,
            entropy: [0; 16],
            instructions,
        }
    }

    #[test]
    fn executes_integer_sequence() {
        let program = program_with_prefix(vec![instruction(0, 0, 1, 0), instruction(23, 0, 2, 0)]);

        let mut registers = RegisterFile::new();
        let mut scratchpad = Scratchpad::new();

        registers.r[0] = 10;
        registers.r[1] = 7;
        registers.r[2] = 3;

        let stats = execute_program(&program, &mut registers, &mut scratchpad, 1000).unwrap();

        assert_eq!(registers.r[0], 14);
        assert_eq!(stats.instructions_executed, 256);
    }

    #[test]
    fn executes_istore_then_memory_read() {
        let program =
            program_with_prefix(vec![instruction(240, 0, 1, 0), instruction(16, 2, 0, 0)]);

        let mut registers = RegisterFile::new();
        let mut scratchpad = Scratchpad::new();

        registers.r[0] = 64;
        registers.r[1] = 100;
        registers.r[2] = 5;

        execute_program(&program, &mut registers, &mut scratchpad, 1000).unwrap();

        assert_eq!(registers.r[2], 105);
    }

    #[test]
    fn rejects_wrong_program_length() {
        let program = VmProgram {
            version: ProgramVersion::V1,
            entropy: [0; 16],
            instructions: vec![instruction(0, 0, 1, 0)],
        };

        let mut registers = RegisterFile::new();
        let mut scratchpad = Scratchpad::new();

        assert!(execute_program(&program, &mut registers, &mut scratchpad, 1000).is_err());
    }
}

#[cfg(test)]
mod official_integral_comparison {
    use super::super::instruction::VmInstruction;
    use super::super::registers::FpuRegister;
    use super::*;

    #[test]
    fn compare_official_cpp_integer_registers() {
        let reference = std::fs::read_to_string(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/vm_integral_reference_v1.txt"
        ))
        .expect("Primero genera la referencia C++");

        let instructions: Vec<VmInstruction> = (0u32..256)
            .map(|i| VmInstruction {
                opcode: i.wrapping_mul(37).wrapping_add(11) as u8,
                dst: i.wrapping_mul(13).wrapping_add(3) as u8,
                src: i.wrapping_mul(17).wrapping_add(5) as u8,
                modifier: i.wrapping_mul(19).wrapping_add(7) as u8,
                immediate: i.wrapping_mul(0x9e3779b9).wrapping_add(0x12345678),
            })
            .collect();

        let program = VmProgram {
            version: ProgramVersion::V1,
            entropy: [0; 16],
            instructions,
        };

        let mut registers = RegisterFile::new();
        let mut scratchpad = Scratchpad::new();

        for i in 0..8 {
            registers.r[i] = 0x123456789abcdef0u64 ^ (i as u64).wrapping_mul(0x9e3779b97f4a7c15);
        }

        for i in 0..4 {
            let lo = 1.25 + i as f64 * 0.5;
            let hi = 2.75 + i as f64 * 0.25;
            let value = FpuRegister::from_bits(lo.to_bits(), hi.to_bits());

            registers.f[i] = value;
            registers.e[i] = value;
            registers.a[i] = value;
        }

        // Igualar el patrón de inicialización del scratchpad C++.
        for address in (0..2097152).step_by(8) {
            let mut bytes = [0u8; 8];

            for (offset, byte) in bytes.iter_mut().enumerate() {
                let i = address + offset;
                *byte = ((i * 131 + (i >> 7) + 17) & 255) as u8;
            }

            scratchpad.write_u64(address, u64::from_le_bytes(bytes));
        }

        let stats = execute_program(&program, &mut registers, &mut scratchpad, 1_000_000)
            .expect("Fallo la ejecucion Rust");

        println!("Instrucciones ejecutadas: {}", stats.instructions_executed);
        println!("Saltos tomados: {}", stats.branches_taken);

        let mut compared = 0;

        for line in reference.lines() {
            let parts: Vec<_> = line.split_whitespace().collect();

            if parts.len() != 3 || parts[0] != "R" {
                continue;
            }

            let index: usize = parts[1].parse().unwrap();
            let expected = u64::from_str_radix(parts[2], 16).unwrap();
            let actual = registers.r[index];

            assert_eq!(
                actual, expected,
                "Diferencia en registro R{}: Rust={:016x}, C++={:016x}",
                index, actual, expected
            );

            compared += 1;
        }

        assert_eq!(compared, 8);
        println!("8/8 registros enteros coinciden con RandomX C++");

        let mut float_compared = 0;

        for line in reference.lines() {
            let parts: Vec<_> = line.split_whitespace().collect();

            if parts.len() != 4 {
                continue;
            }

            let index: usize = parts[1].parse().unwrap();
            let lane: usize = parts[2].parse().unwrap();
            let expected = u64::from_str_radix(parts[3], 16).unwrap();

            let bits = match parts[0] {
                "F" => registers.f[index].bits(),
                "E" => registers.e[index].bits(),
                "A" => registers.a[index].bits(),
                _ => continue,
            };

            let actual = bits[lane];

            assert_eq!(
                actual, expected,
                "Diferencia en {}{} lane {}: Rust={:016x}, C++={:016x}",
                parts[0], index, lane, actual, expected
            );

            float_compared += 1;
        }

        let expected_hash = reference
            .lines()
            .find_map(|line| line.strip_prefix("SCRATCHPAD_SHA256 "))
            .expect("Falta el SHA256 oficial");

        use sha2::{Digest, Sha256};

        let actual_hash = Sha256::digest(scratchpad.as_bytes());

        let actual_hex: String = actual_hash.iter().map(|b| format!("{:02x}", b)).collect();

        assert_eq!(
            actual_hex, expected_hash,
            "El scratchpad Rust difiere del oficial"
        );

        println!("Scratchpad 2 MiB: SHA256 coincide con C++");

        assert_eq!(float_compared, 24);
        println!("24/24 valores FPU coinciden con RandomX C++");
    }
}

#[cfg(test)]
mod branch_integration_tests {
    use super::super::instruction::VmInstruction;
    use super::*;

    fn instruction(opcode: u8, dst: u8, src: u8, modifier: u8, immediate: u32) -> VmInstruction {
        VmInstruction {
            opcode,
            dst,
            src,
            modifier,
            immediate,
        }
    }

    #[test]
    fn branch_is_taken_and_execution_terminates() {
        let mut instructions = vec![instruction(116, 0, 0, 0, 0); 256];

        // CBRANCH: inmediato=0x100, mascara=0xff00,
        // destino=-1 (vuelve a la instruccion 0).
        instructions[0] = instruction(214, 0, 0, 0, 0);

        let program = VmProgram {
            version: ProgramVersion::V1,
            entropy: [0; 16],
            instructions,
        };

        let mut registers = RegisterFile::new();
        let mut scratchpad = Scratchpad::new();

        registers.r[0] = 0xff00;

        let stats = execute_program(&program, &mut registers, &mut scratchpad, 10_000)
            .expect("La ejecucion no termino");

        assert_eq!(stats.branches_taken, 1);
        assert_eq!(stats.instructions_executed, 257);
        assert_eq!(registers.r[0], 0x10100);

        println!(
            "CBRANCH PASS: {} salto, {} instrucciones, R0={:#x}",
            stats.branches_taken, stats.instructions_executed, registers.r[0]
        );
    }
}

#[cfg(test)]
mod cfround_integration_tests {
    use super::super::instruction::VmInstruction;
    use super::*;
    use crate::vm::registers::FpuRegister;

    fn ins(opcode: u8, dst: u8, src: u8) -> VmInstruction {
        VmInstruction {
            opcode,
            dst,
            src,
            modifier: 0,
            immediate: 0,
        }
    }

    #[test]
    fn cfround_controls_fadd_r() {
        let expected = [
            0x3ff0000000000000u64,
            0x3ff0000000000000u64,
            0x3ff0000000000001u64,
            0x3ff0000000000000u64,
        ];

        for mode in 0..4usize {
            // ISWAP_R con dst == src es relleno.
            let mut instructions = vec![ins(116, 0, 0); 256];

            // CFROUND usa R0.
            instructions[0] = ins(239, 0, 0);

            // FADD_R: F0 += A0.
            instructions[1] = ins(124, 0, 0);

            let program = VmProgram {
                version: ProgramVersion::V1,
                entropy: [0; 16],
                instructions,
            };

            let mut registers = RegisterFile::new();
            let mut scratchpad = Scratchpad::new();

            registers.r[0] = mode as u64;

            registers.f[0] = FpuRegister { lo: 1.0, hi: 1.0 };

            registers.a[0] = FpuRegister {
                lo: 2f64.powi(-53),
                hi: 2f64.powi(-53),
            };

            let stats = execute_program(&program, &mut registers, &mut scratchpad, 1000)
                .expect("Fallo de ejecucion");

            let bits = registers.f[0].bits();

            println!(
                "CFROUND mode={} FADD_R={:016x} esperado={:016x}",
                mode, bits[0], expected[mode]
            );

            assert_eq!(stats.final_rounding_mode, mode as u32);
            assert_eq!(bits[0], expected[mode]);
            assert_eq!(bits[1], expected[mode]);
        }
    }
}

#[cfg(test)]
mod compiled_reuse_tests {
    use super::*;
    use crate::vm::instruction::VmInstruction;

    #[test]
    fn compiled_program_can_be_reused() {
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
        let mut scratchpad = Scratchpad::new();

        for iteration in 0..3 {
            let stats = execute_compiled_program(
                &program,
                &compiled,
                &mut registers,
                &mut scratchpad,
                1000,
                0,
            )
            .unwrap();

            assert_eq!(stats.instructions_executed, 256);
            assert_eq!(stats.branches_taken, 0);

            println!(
                "Iteracion {}: {} instrucciones",
                iteration + 1,
                stats.instructions_executed
            );
        }
    }
}

#[cfg(test)]
mod cfround_v086_tests {
    use super::*;
    use crate::vm::instruction::VmInstruction;
    use crate::vm::opcodes::{VmOpcode, decode_opcode};
    use crate::vm::registers::FpuRegister;

    #[test]
    fn cfround_changes_fpu_result() {
        let cfround = (0u16..=255)
            .find(|&op| decode_opcode(op as u8) == VmOpcode::Cfround)
            .unwrap() as u8;

        let fadd = (0u16..=255)
            .find(|&op| decode_opcode(op as u8) == VmOpcode::FaddR)
            .unwrap() as u8;

        let nop = (0u16..=255)
            .find(|&op| decode_opcode(op as u8) == VmOpcode::Nop)
            .map(|op| op as u8)
            .unwrap_or(116);

        println!("CFROUND={} FADD_R={}", cfround, fadd);

        let expected = [
            0x3ff0000000000000u64,
            0x3ff0000000000000,
            0x3ff0000000000001,
            0x3ff0000000000000,
        ];

        for mode in 0..4u64 {
            let mut instructions = vec![
                VmInstruction {
                    opcode: nop,
                    dst: 0,
                    src: 0,
                    modifier: 0,
                    immediate: 0,
                };
                256
            ];

            instructions[0] = VmInstruction {
                opcode: cfround,
                dst: 0,
                src: 0,
                modifier: 0,
                immediate: 0,
            };

            instructions[1] = VmInstruction {
                opcode: fadd,
                dst: 0,
                src: 0,
                modifier: 0,
                immediate: 0,
            };

            let program = VmProgram {
                version: ProgramVersion::V1,
                entropy: [0; 16],
                instructions,
            };

            let mut registers = RegisterFile::new();
            let mut scratchpad = Scratchpad::new();

            registers.r[0] = mode;
            registers.f[0] = FpuRegister { lo: 1.0, hi: 1.0 };
            registers.a[0] = FpuRegister {
                lo: 2f64.powi(-53),
                hi: 2f64.powi(-53),
            };

            let stats = execute_program(&program, &mut registers, &mut scratchpad, 1000).unwrap();

            assert_eq!(stats.final_rounding_mode, mode as u32);
            assert_eq!(registers.f[0].bits()[0], expected[mode as usize]);
            assert_eq!(registers.f[0].bits()[1], expected[mode as usize]);

            println!("Modo {}: correcto", mode);
        }
    }
}

#[cfg(test)]
mod hybrid_jit_tests {
    use super::*;
    use crate::vm::instruction::VmInstruction;
    use crate::vm::jit::runtime::JitRuntime;
    use crate::vm::opcodes::decode_opcode;

    fn opcode_for(target: VmOpcode) -> u8 {
        (0..=255u8)
            .find(|&byte| decode_opcode(byte) == target)
            .unwrap()
    }

    #[test]
    fn hybrid_matches_interpreter_256_instructions() {
        let operations = [
            VmOpcode::IaddRs,
            VmOpcode::ImulR,
            VmOpcode::IxorR,
            VmOpcode::FswapR,
            VmOpcode::IsubR,
            VmOpcode::InegR,
            VmOpcode::IrorR,
            VmOpcode::IswapR,
        ];

        let instructions: Vec<VmInstruction> = (0..256)
            .map(|i| VmInstruction {
                opcode: opcode_for(operations[i % operations.len()]),
                dst: (i % 8) as u8,
                src: ((i + 3) % 8) as u8,
                modifier: (i % 4) as u8,
                immediate: (i as u32).wrapping_mul(12345),
            })
            .collect();

        let program = VmProgram {
            version: ProgramVersion::V1,
            entropy: [0; 16],
            instructions,
        };

        let compiled = compile_program(&program.instructions).unwrap();
        let jit = JitRuntime::new(&compiled).unwrap();

        let mut reference = RegisterFile::new();

        for i in 0..8 {
            reference.r[i] = 0x1234_5678_9abc_def0u64.wrapping_add(i as u64);
        }

        let mut hybrid = reference;

        let mut reference_sp = Scratchpad::new();
        let mut hybrid_sp = Scratchpad::new();

        let expected = execute_compiled_program(
            &program,
            &compiled,
            &mut reference,
            &mut reference_sp,
            10000,
            0,
        )
        .unwrap();

        let actual = execute_compiled_program_with_jit(
            &program,
            &compiled,
            &mut hybrid,
            &mut hybrid_sp,
            10000,
            0,
            Some(&jit),
        )
        .unwrap();

        assert_eq!(reference.r, hybrid.r);

        for i in 0..4 {
            assert_eq!(reference.f[i].bits(), hybrid.f[i].bits());
            assert_eq!(reference.e[i].bits(), hybrid.e[i].bits());
            assert_eq!(reference.a[i].bits(), hybrid.a[i].bits());
        }

        assert_eq!(reference_sp.as_bytes(), hybrid_sp.as_bytes());
        assert_eq!(expected, actual);

        println!(
            "JIT HYBRID: 256 instrucciones, {} bloques, equivalencia completa",
            jit.block_count()
        );
    }
}

#[cfg(test)]
mod hybrid_branch_tests {
    use super::*;
    use crate::vm::instruction::VmInstruction;
    use crate::vm::jit::runtime::JitRuntime;
    use crate::vm::opcodes::decode_opcode;

    fn ins(opcode: u8, dst: u8, src: u8) -> VmInstruction {
        VmInstruction {
            opcode,
            dst,
            src,
            modifier: 0,
            immediate: 0,
        }
    }

    fn opcode_for(target: VmOpcode) -> u8 {
        (0..=255u8)
            .find(|&byte| decode_opcode(byte) == target)
            .unwrap()
    }

    #[test]
    fn hybrid_cbranch_matches_interpreter() {
        let mut instructions = vec![ins(116, 0, 0); 256];

        // CBRANCH con salto al inicio.
        instructions[0] = ins(214, 0, 0);

        // Bloque entero posterior al salto.
        let iadd = opcode_for(VmOpcode::IaddRs);

        instructions[1] = ins(iadd, 1, 2);
        instructions[2] = ins(iadd, 3, 4);

        let program = VmProgram {
            version: ProgramVersion::V1,
            entropy: [0; 16],
            instructions,
        };

        let compiled = compile_program(&program.instructions).unwrap();
        let jit = JitRuntime::new(&compiled).unwrap();

        let mut reference = RegisterFile::new();
        reference.r[0] = 0xff00;
        reference.r[2] = 7;
        reference.r[4] = 11;

        let mut hybrid = reference;

        let mut reference_sp = Scratchpad::new();
        let mut hybrid_sp = Scratchpad::new();

        let expected = execute_compiled_program(
            &program,
            &compiled,
            &mut reference,
            &mut reference_sp,
            10_000,
            0,
        )
        .unwrap();

        let actual = execute_compiled_program_with_jit(
            &program,
            &compiled,
            &mut hybrid,
            &mut hybrid_sp,
            10_000,
            0,
            Some(&jit),
        )
        .unwrap();

        assert_eq!(reference.r, hybrid.r);
        assert_eq!(reference_sp.as_bytes(), hybrid_sp.as_bytes());
        assert_eq!(expected, actual);

        assert_eq!(actual.branches_taken, 1);
        assert_eq!(actual.instructions_executed, 257);
        assert_eq!(hybrid.r[0], 0x10100);

        println!(
            "JIT CBRANCH: {} saltos, {} instrucciones, {} bloques",
            actual.branches_taken,
            actual.instructions_executed,
            jit.block_count()
        );
    }
}

#[cfg(test)]
mod hybrid_midblock_tests {
    use super::*;
    use crate::vm::instruction::VmInstruction;
    use crate::vm::jit::runtime::JitRuntime;
    use crate::vm::opcodes::decode_opcode;

    fn opcode_for(target: VmOpcode) -> u8 {
        (0..=255u8)
            .find(|&byte| decode_opcode(byte) == target)
            .unwrap()
    }

    fn ins(opcode: u8, dst: u8, src: u8) -> VmInstruction {
        VmInstruction {
            opcode,
            dst,
            src,
            modifier: 0,
            immediate: 0,
        }
    }

    #[test]
    fn hybrid_branch_enters_middle_of_jit_block() {
        let mut instructions = vec![ins(116, 0, 0); 256];

        let iadd = opcode_for(VmOpcode::IaddRs);

        instructions[0] = ins(iadd, 2, 3);
        instructions[1] = ins(iadd, 4, 5);
        instructions[2] = ins(214, 2, 0);

        let program = VmProgram {
            version: ProgramVersion::V1,
            entropy: [0; 16],
            instructions,
        };

        let compiled = compile_program(&program.instructions).unwrap();
        let jit = JitRuntime::new(&compiled).unwrap();

        assert_eq!(compiled[2].branch.unwrap().target, 0);

        let mut reference = RegisterFile::new();

        reference.r[2] = 0xff00;
        reference.r[3] = 0;
        reference.r[4] = 100;
        reference.r[5] = 7;

        let mut hybrid = reference;

        let mut reference_sp = Scratchpad::new();
        let mut hybrid_sp = Scratchpad::new();

        let expected = execute_compiled_program(
            &program,
            &compiled,
            &mut reference,
            &mut reference_sp,
            10_000,
            0,
        )
        .unwrap();

        let actual = execute_compiled_program_with_jit(
            &program,
            &compiled,
            &mut hybrid,
            &mut hybrid_sp,
            10_000,
            0,
            Some(&jit),
        )
        .unwrap();

        assert_eq!(expected, actual);
        assert_eq!(reference.r, hybrid.r);
        assert_eq!(reference_sp.as_bytes(), hybrid_sp.as_bytes());

        assert_eq!(actual.branches_taken, 1);
        assert_eq!(actual.instructions_executed, 258);

        // PC 1 se ejecuta dos veces; PC 0 solamente una.
        assert_eq!(hybrid.r[4], 114);
        assert_eq!(hybrid.r[2], 0x10100);

        println!(
            "JIT MIDBLOCK: salto a PC 1, {} instrucciones, R4={}",
            actual.instructions_executed, hybrid.r[4]
        );
    }
}

#[cfg(test)]
mod hybrid_step_limit_tests {
    use super::*;
    use crate::vm::instruction::VmInstruction;
    use crate::vm::jit::runtime::JitRuntime;
    use crate::vm::opcodes::{VmOpcode, decode_opcode};

    #[test]
    fn hybrid_respects_exact_step_limit() {
        let iadd = (0..=255u8)
            .find(|&op| decode_opcode(op) == VmOpcode::IaddRs)
            .unwrap();

        let instructions = vec![
            VmInstruction {
                opcode: iadd,
                dst: 0,
                src: 1,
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
        let jit = JitRuntime::new(&compiled).unwrap();

        let mut reference = RegisterFile::new();
        reference.r[0] = 10;
        reference.r[1] = 7;

        let mut hybrid = reference;

        let mut sp_reference = Scratchpad::new();
        let mut sp_hybrid = Scratchpad::new();

        let expected =
            execute_compiled_program(&program, &compiled, &mut reference, &mut sp_reference, 3, 0)
                .unwrap_err();

        let actual = execute_compiled_program_with_jit(
            &program,
            &compiled,
            &mut hybrid,
            &mut sp_hybrid,
            3,
            0,
            Some(&jit),
        )
        .unwrap_err();

        assert_eq!(expected, actual);
        assert_eq!(reference.r, hybrid.r);
        assert_eq!(reference.r[0], 31);
        assert_eq!(sp_reference.as_bytes(), sp_hybrid.as_bytes());

        println!(
            "JIT STEP LIMIT: 3 instrucciones exactas, R0={}, error={}",
            hybrid.r[0], actual
        );
    }
}

#[cfg(test)]
mod hybrid_mixed_tests {
    use super::*;
    use crate::vm::instruction::VmInstruction;
    use crate::vm::jit::runtime::JitRuntime;
    use crate::vm::opcodes::decode_opcode;
    use crate::vm::registers::FpuRegister;

    fn opcode_for(target: VmOpcode) -> u8 {
        (0..=255u8).find(|&op| decode_opcode(op) == target).unwrap()
    }

    fn ins(opcode: u8, dst: u8, src: u8) -> VmInstruction {
        VmInstruction {
            opcode,
            dst,
            src,
            modifier: 0,
            immediate: 0,
        }
    }

    #[test]
    fn hybrid_mixed_program_matches_interpreter() {
        for mode in 0..4u32 {
            let mut instructions = vec![ins(116, 0, 0); 256];

            let iadd = opcode_for(VmOpcode::IaddRs);

            // Bloque JIT inicial.
            instructions[0] = ins(iadd, 2, 3);
            instructions[1] = ins(iadd, 4, 5);

            // Scratchpad[64] = R1.
            instructions[2] = ins(240, 0, 1);

            // R6 += Scratchpad[64].
            instructions[3] = ins(16, 6, 0);

            // CFROUND usa R7.
            instructions[4] = ins(239, 0, 7);

            // F0 += A0.
            instructions[5] = ins(124, 0, 0);

            // Segundo bloque JIT.
            instructions[6] = ins(iadd, 2, 3);
            instructions[7] = ins(iadd, 4, 5);

            // CBRANCH sobre R0.
            instructions[8] = ins(214, 0, 0);

            let program = VmProgram {
                version: ProgramVersion::V1,
                entropy: [0; 16],
                instructions,
            };

            let compiled = compile_program(&program.instructions).unwrap();
            let jit = JitRuntime::new(&compiled).unwrap();

            let mut reference = RegisterFile::new();

            reference.r[0] = 64;
            reference.r[1] = 100;
            reference.r[2] = 10;
            reference.r[3] = 3;
            reference.r[4] = 20;
            reference.r[5] = 7;
            reference.r[6] = 5;
            reference.r[7] = mode as u64;

            reference.f[0] = FpuRegister { lo: 1.0, hi: 1.0 };

            reference.a[0] = FpuRegister {
                lo: 2f64.powi(-53),
                hi: 2f64.powi(-53),
            };

            let mut hybrid = reference;

            let mut sp_reference = Scratchpad::new();
            let mut sp_hybrid = Scratchpad::new();

            let expected = execute_compiled_program(
                &program,
                &compiled,
                &mut reference,
                &mut sp_reference,
                10_000,
                0,
            )
            .unwrap();

            let actual = execute_compiled_program_with_jit(
                &program,
                &compiled,
                &mut hybrid,
                &mut sp_hybrid,
                10_000,
                0,
                Some(&jit),
            )
            .unwrap();

            assert_eq!(expected, actual);
            assert_eq!(reference.r, hybrid.r);

            for i in 0..4 {
                assert_eq!(reference.f[i].bits(), hybrid.f[i].bits());
                assert_eq!(reference.e[i].bits(), hybrid.e[i].bits());
                assert_eq!(reference.a[i].bits(), hybrid.a[i].bits());
            }

            assert_eq!(sp_reference.as_bytes(), sp_hybrid.as_bytes());

            assert_eq!(actual.final_rounding_mode, mode);
            assert_eq!(hybrid.r[6], 105);

            println!(
                "JIT MIXED: modo={}, pasos={}, bloques={}, R6={}",
                mode,
                actual.instructions_executed,
                jit.block_count(),
                hybrid.r[6]
            );
        }
    }
}

#[cfg(test)]
mod hybrid_randomized_tests {
    use super::*;
    use crate::vm::instruction::VmInstruction;
    use crate::vm::jit::runtime::JitRuntime;
    use crate::vm::registers::FpuRegister;

    fn next_random(state: &mut u64) -> u64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state
    }

    #[test]
    fn hybrid_100_programs_match_interpreter() {
        let mut seed = 0x1234_5678_9abc_def0u64;

        for case in 0..100 {
            let instructions: Vec<VmInstruction> = (0..256)
                .map(|_| VmInstruction {
                    opcode: next_random(&mut seed) as u8,
                    dst: next_random(&mut seed) as u8,
                    src: next_random(&mut seed) as u8,
                    modifier: next_random(&mut seed) as u8,
                    immediate: next_random(&mut seed) as u32,
                })
                .collect();

            let program = VmProgram {
                version: ProgramVersion::V1,
                entropy: [0; 16],
                instructions,
            };

            let compiled = compile_program(&program.instructions).unwrap();
            let jit = JitRuntime::new(&compiled).unwrap();

            let mut reference = RegisterFile::new();

            for r in &mut reference.r {
                *r = next_random(&mut seed);
            }

            for i in 0..4 {
                let lo = 1.0 + (next_random(&mut seed) % 100) as f64 / 100.0;
                let hi = 1.0 + (next_random(&mut seed) % 100) as f64 / 100.0;

                reference.f[i] = FpuRegister { lo, hi };
                reference.e[i] = FpuRegister { lo, hi };
                reference.a[i] = FpuRegister { lo, hi };
            }

            let mut hybrid = reference;

            let mut sp_reference = Scratchpad::new();
            let mut sp_hybrid = Scratchpad::new();

            let expected = execute_compiled_program(
                &program,
                &compiled,
                &mut reference,
                &mut sp_reference,
                100_000,
                0,
            );

            let actual = execute_compiled_program_with_jit(
                &program,
                &compiled,
                &mut hybrid,
                &mut sp_hybrid,
                100_000,
                0,
                Some(&jit),
            );

            match (expected, actual) {
                (Ok(a), Ok(b)) => assert_eq!(a, b, "case={case}"),
                (Err(a), Err(b)) => assert_eq!(a, b, "case={case}"),
                (a, b) => panic!("Diferencia en resultado, case={case}: {a:?} vs {b:?}"),
            }

            assert_eq!(reference.r, hybrid.r, "R case={case}");

            for i in 0..4 {
                assert_eq!(
                    reference.f[i].bits(),
                    hybrid.f[i].bits(),
                    "F case={case}, i={i}"
                );
                assert_eq!(
                    reference.e[i].bits(),
                    hybrid.e[i].bits(),
                    "E case={case}, i={i}"
                );
                assert_eq!(
                    reference.a[i].bits(),
                    hybrid.a[i].bits(),
                    "A case={case}, i={i}"
                );
            }

            assert_eq!(
                sp_reference.as_bytes(),
                sp_hybrid.as_bytes(),
                "Scratchpad case={case}"
            );
        }

        println!("JIT RANDOMIZED: 100 programas x 256 instrucciones, equivalencia completa");
    }
}

#[cfg(test)]
mod hybrid_identity_tests {
    use super::*;
    use crate::vm::instruction::VmInstruction;
    use crate::vm::jit::runtime::JitRuntime;

    #[test]
    fn rejects_jit_from_different_program() {
        let mut instructions_a = vec![
            VmInstruction {
                opcode: 116,
                dst: 0,
                src: 0,
                modifier: 0,
                immediate: 0,
            };
            256
        ];

        instructions_a[0].opcode = 0;
        instructions_a[0].dst = 0;
        instructions_a[0].src = 1;

        let mut instructions_b = instructions_a.clone();
        instructions_b[0].immediate = 12345;

        let program_b = VmProgram {
            version: ProgramVersion::V1,
            entropy: [0; 16],
            instructions: instructions_b,
        };

        let compiled_a = compile_program(&instructions_a).unwrap();
        let compiled_b = compile_program(&program_b.instructions).unwrap();

        let jit_a = JitRuntime::new(&compiled_a).unwrap();

        assert!(jit_a.matches_program(&compiled_a));
        assert!(!jit_a.matches_program(&compiled_b));

        let mut registers = RegisterFile::new();
        registers.r[0] = 10;
        registers.r[1] = 7;

        let mut scratchpad = Scratchpad::new();

        let error = execute_compiled_program_with_jit(
            &program_b,
            &compiled_b,
            &mut registers,
            &mut scratchpad,
            1000,
            0,
            Some(&jit_a),
        )
        .unwrap_err();

        assert!(error.contains("incompatible"), "Error inesperado: {error}");

        assert_eq!(registers.r[0], 10);
        assert_eq!(registers.r[1], 7);

        println!("JIT IDENTITY: programa incompatible rechazado");
    }
}
