pub mod blocks;
mod code_page;
pub(crate) mod full;
pub mod grouped;
pub mod integer;
pub mod memory;
pub mod runtime;
use cranelift_codegen::Context;
use cranelift_codegen::ir::{AbiParam, InstBuilder, MemFlagsData, types};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::{FuncId, Linkage, Module};
use std::mem::ManuallyDrop;

use crate::vm::instruction::VmInstruction;
use crate::vm::opcodes::decode_opcode;
use crate::vm::registers::RegisterFile;

pub struct DeephashJit {
    module: ManuallyDrop<JITModule>,
    context: Context,
    builder_context: FunctionBuilderContext,
    next_function_id: usize,
}

impl Drop for DeephashJit {
    fn drop(&mut self) {
        // JIT callers borrow the owner or keep it alive while using raw function pointers.
        unsafe { ManuallyDrop::take(&mut self.module).free_memory() }
    }
}

impl DeephashJit {
    pub fn new() -> Result<Self, String> {
        let opt_level = std::env::var("DEEPHASH_JIT_OPT").unwrap_or_else(|_| "none".to_string());

        if !matches!(opt_level.as_str(), "none" | "speed" | "speed_and_size") {
            return Err(format!("Nivel JIT no válido: {opt_level}"));
        }

        let builder = JITBuilder::with_flags(
            &[("opt_level", opt_level.as_str())],
            cranelift_module::default_libcall_names(),
        )
        .map_err(|e| e.to_string())?;

        let module = JITModule::new(builder);
        let context = module.make_context();

        Ok(Self {
            module: ManuallyDrop::new(module),
            context,
            builder_context: FunctionBuilderContext::new(),
            next_function_id: 0,
        })
    }

    pub fn compile_integer_sequence(
        &mut self,
        instructions: &[VmInstruction],
    ) -> Result<FuncId, String> {
        self.module.clear_context(&mut self.context);

        self.context
            .func
            .signature
            .params
            .push(AbiParam::new(self.module.target_config().pointer_type()));

        let frontend_config = self.module.target_config();
        let phase_start = std::time::Instant::now();

        {
            let mut builder =
                FunctionBuilder::new(&mut self.context.func, &mut self.builder_context);

            let block = builder.create_block();
            builder.append_block_params_for_function_params(block);
            builder.switch_to_block(block);
            builder.seal_block(block);

            let registers = builder.block_params(block)[0];

            for instruction in instructions {
                let opcode = decode_opcode(instruction.opcode);

                integer::emit_integer_instruction(&mut builder, registers, *instruction, opcode)?;
            }

            builder.ins().return_(&[]);
            builder.finalize(frontend_config);
        }

        let ir_ms = phase_start.elapsed().as_secs_f64() * 1000.0;
        let declare_start = std::time::Instant::now();

        let function_name = format!("deephash_jit_integer_sequence_{}", self.next_function_id);
        self.next_function_id += 1;

        let function_id = self
            .module
            .declare_function(&function_name, Linkage::Local, &self.context.func.signature)
            .map_err(|e| e.to_string())?;

        let declare_ms = declare_start.elapsed().as_secs_f64() * 1000.0;
        let define_start = std::time::Instant::now();

        self.module
            .define_function(function_id, &mut self.context)
            .map_err(|e| e.to_string())?;

        let define_ms = define_start.elapsed().as_secs_f64() * 1000.0;

        if std::env::var("DEEPHASH_JIT_PHASE").as_deref() == Ok("1") {
            eprintln!(
                "JIT_PHASE instructions={} ir_ms={:.6} declare_ms={:.6} define_ms={:.6}",
                instructions.len(),
                ir_ms,
                declare_ms,
                define_ms
            );
        }

        self.module.clear_context(&mut self.context);

        Ok(function_id)
    }

    pub fn compile_mixed_sequence(
        &mut self,
        instructions: &[VmInstruction],
    ) -> Result<FuncId, String> {
        self.module.clear_context(&mut self.context);

        let pointer_type = self.module.target_config().pointer_type();

        self.context
            .func
            .signature
            .params
            .push(AbiParam::new(pointer_type));
        self.context
            .func
            .signature
            .params
            .push(AbiParam::new(pointer_type));

        let frontend_config = self.module.target_config();
        let phase_start = std::time::Instant::now();

        {
            let mut builder =
                FunctionBuilder::new(&mut self.context.func, &mut self.builder_context);

            let block = builder.create_block();
            builder.append_block_params_for_function_params(block);
            builder.switch_to_block(block);
            builder.seal_block(block);

            let registers = builder.block_params(block)[0];
            let scratchpad = builder.block_params(block)[1];

            for instruction in instructions {
                let opcode = decode_opcode(instruction.opcode);

                if matches!(
                    opcode,
                    crate::vm::opcodes::VmOpcode::IaddM
                        | crate::vm::opcodes::VmOpcode::IxorM
                        | crate::vm::opcodes::VmOpcode::IsubM
                        | crate::vm::opcodes::VmOpcode::ImulM
                ) {
                    memory::emit_iadd_m(&mut builder, registers, scratchpad, *instruction, opcode)?;
                } else {
                    integer::emit_integer_instruction(
                        &mut builder,
                        registers,
                        *instruction,
                        opcode,
                    )?;
                }
            }

            builder.ins().return_(&[]);
            builder.finalize(frontend_config);
        }

        let ir_ms = phase_start.elapsed().as_secs_f64() * 1000.0;
        let declare_start = std::time::Instant::now();

        let function_name = format!("deephash_jit_mixed_sequence_{}", self.next_function_id);
        self.next_function_id += 1;

        let function_id = self
            .module
            .declare_function(&function_name, Linkage::Local, &self.context.func.signature)
            .map_err(|e| e.to_string())?;

        let declare_ms = declare_start.elapsed().as_secs_f64() * 1000.0;
        let define_start = std::time::Instant::now();

        self.module
            .define_function(function_id, &mut self.context)
            .map_err(|e| e.to_string())?;

        let define_ms = define_start.elapsed().as_secs_f64() * 1000.0;

        if std::env::var("DEEPHASH_JIT_PHASE").as_deref() == Ok("1") {
            eprintln!(
                "JIT_PHASE instructions={} ir_ms={:.6} declare_ms={:.6} define_ms={:.6}",
                instructions.len(),
                ir_ms,
                declare_ms,
                define_ms
            );
        }

        self.module.clear_context(&mut self.context);

        Ok(function_id)
    }

    pub fn finalize_integer_sequences(&mut self, ids: &[FuncId]) -> Result<Vec<*const u8>, String> {
        self.module
            .finalize_definitions()
            .map_err(|e| e.to_string())?;

        Ok(ids
            .iter()
            .map(|&id| self.module.get_finalized_function(id))
            .collect())
    }

    pub fn compile_iadd_m_test(&mut self, instruction: VmInstruction) -> Result<*const u8, String> {
        let mut context = self.module.make_context();
        let pointer_type = self.module.target_config().pointer_type();

        context
            .func
            .signature
            .params
            .push(AbiParam::new(pointer_type));
        context
            .func
            .signature
            .params
            .push(AbiParam::new(pointer_type));

        let mut builder_context = FunctionBuilderContext::new();
        let frontend_config = self.module.target_config();

        {
            let mut builder = FunctionBuilder::new(&mut context.func, &mut builder_context);

            let block = builder.create_block();
            builder.append_block_params_for_function_params(block);
            builder.switch_to_block(block);
            builder.seal_block(block);

            let registers = builder.block_params(block)[0];
            let scratchpad = builder.block_params(block)[1];

            memory::emit_iadd_m(
                &mut builder,
                registers,
                scratchpad,
                instruction,
                decode_opcode(instruction.opcode),
            )?;

            builder.ins().return_(&[]);
            builder.finalize(frontend_config);
        }

        let function_name = format!("deephash_jit_iadd_m_test_{}", self.next_function_id);
        self.next_function_id += 1;

        let function_id = self
            .module
            .declare_function(&function_name, Linkage::Local, &context.func.signature)
            .map_err(|e| e.to_string())?;

        self.module
            .define_function(function_id, &mut context)
            .map_err(|e| e.to_string())?;

        self.module.clear_context(&mut context);

        self.module
            .finalize_definitions()
            .map_err(|e| e.to_string())?;

        Ok(self.module.get_finalized_function(function_id))
    }

    pub fn compile_iadd(&mut self) -> Result<*const u8, String> {
        let mut context = self.module.make_context();

        context
            .func
            .signature
            .params
            .push(AbiParam::new(self.module.target_config().pointer_type()));

        let mut builder_context = FunctionBuilderContext::new();
        let frontend_config = self.module.target_config();

        {
            let mut builder = FunctionBuilder::new(&mut context.func, &mut builder_context);

            let block = builder.create_block();
            builder.append_block_params_for_function_params(block);
            builder.switch_to_block(block);
            builder.seal_block(block);

            let registers = builder.block_params(block)[0];

            let r0 = builder
                .ins()
                .load(types::I64, MemFlagsData::new(), registers, 0);

            let r1 = builder
                .ins()
                .load(types::I64, MemFlagsData::new(), registers, 8);

            let result = builder.ins().iadd(r0, r1);

            builder
                .ins()
                .store(MemFlagsData::new(), result, registers, 0);

            builder.ins().return_(&[]);
            builder.finalize(frontend_config);
        }

        let function_id = self
            .module
            .declare_function("deephash_jit_iadd", Linkage::Local, &context.func.signature)
            .map_err(|e| e.to_string())?;

        self.module
            .define_function(function_id, &mut context)
            .map_err(|e| e.to_string())?;

        self.module.clear_context(&mut context);

        self.module
            .finalize_definitions()
            .map_err(|e| e.to_string())?;

        Ok(self.module.get_finalized_function(function_id))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jit_iadd_m_randomized_differential() {
        use crate::vm::execute::execute_memory_instruction;
        use crate::vm::scratchpad::Scratchpad;

        type NativeFunction = extern "C" fn(*mut RegisterFile, *const u8);

        let mut seed = 0xDEADBEEF12345678u64;

        fn next(seed: &mut u64) -> u64 {
            *seed ^= *seed << 13;
            *seed ^= *seed >> 7;
            *seed ^= *seed << 17;
            *seed
        }

        let mut scratchpad = Scratchpad::new();

        for index in 0..1000 {
            let dst = (next(&mut seed) % 8) as u8;
            let src = (next(&mut seed) % 8) as u8;
            let modifier = next(&mut seed) as u8;
            let immediate = next(&mut seed) as u32;

            let instruction = VmInstruction {
                opcode: 16,
                dst,
                src,
                modifier,
                immediate,
            };

            let mut expected = RegisterFile::new();

            for register in &mut expected.r {
                *register = next(&mut seed);
            }

            let mut actual = expected;

            let address =
                Scratchpad::address(expected.r[src as usize], immediate, modifier, dst == src);

            scratchpad.write_u64(address, next(&mut seed));

            execute_memory_instruction(&mut expected, instruction, &scratchpad).unwrap();

            let mut jit = DeephashJit::new().unwrap();

            let pointer = jit.compile_iadd_m_test(instruction).unwrap();

            // SAFETY: Punteros válidos durante la llamada;
            // el scratchpad conserva su tamaño de 2 MiB.
            let execute: NativeFunction = unsafe { std::mem::transmute(pointer) };

            execute(&mut actual, scratchpad.as_bytes().as_ptr());

            assert_eq!(
                actual.r, expected.r,
                "Diferencia en caso {index}, dst={dst}, src={src}, modifier={modifier}, immediate={immediate:#x}"
            );
        }

        println!("OK: 1000 casos diferenciales IADD_M");
    }

    #[test]
    fn jit_iadd_m_matches_interpreter() {
        use crate::vm::execute::execute_memory_instruction;
        use crate::vm::scratchpad::{
            SCRATCHPAD_L1_MASK, SCRATCHPAD_L2_MASK, SCRATCHPAD_L3_MASK, Scratchpad,
        };

        type NativeFunction = extern "C" fn(*mut RegisterFile, *const u8);

        let cases: &[(u8, u8, u8, u32, u64, u64)] = &[
            // dst, src, modifier, immediate, destino, fuente
            (0, 1, 1, 0, 10, 128),
            (0, 1, 0, 0, 100, 256),
            (0, 0, 0, 0, 500, 500),
            (2, 3, 1, 0xffffffff, 1000, 4096),
            (4, 5, 0, 0x80000000, u64::MAX, 8192),
            (6, 7, 3, 0x7fffffff, 123, u64::MAX),
            (1, 1, 0, 0xffffffff, u64::MAX, u64::MAX),
        ];

        for &(dst, src, modifier, immediate, dst_value, src_value) in cases {
            let instruction = VmInstruction {
                opcode: 16,
                dst,
                src,
                modifier,
                immediate,
            };

            assert_eq!(
                decode_opcode(instruction.opcode),
                crate::vm::opcodes::VmOpcode::IaddM,
                "El opcode 16 no corresponde a IADD_M"
            );

            let mut scratchpad = Scratchpad::new();

            let mut expected = RegisterFile::new();
            expected.r[dst as usize] = dst_value;
            expected.r[src as usize] = src_value;

            let mut actual = expected.clone();

            let address =
                Scratchpad::address(expected.r[src as usize], immediate, modifier, dst == src);

            let mask = if dst == src {
                SCRATCHPAD_L3_MASK
            } else if modifier & 3 != 0 {
                SCRATCHPAD_L1_MASK
            } else {
                SCRATCHPAD_L2_MASK
            };

            assert!(address <= mask);
            assert_eq!(address % 8, 0);

            scratchpad.write_u64(address, 0xFEDCBA9876543210);

            execute_memory_instruction(&mut expected, instruction, &scratchpad).unwrap();

            let mut jit = DeephashJit::new().unwrap();

            let pointer = jit.compile_iadd_m_test(instruction).unwrap();

            // SAFETY:
            // La función JIT recibe dos punteros válidos.
            // El scratchpad tiene 2 MiB y el cálculo de
            // dirección se enmascara a un rango válido.
            // DeephashJit permanece vivo durante la llamada.
            let execute: NativeFunction = unsafe { std::mem::transmute(pointer) };

            execute(&mut actual, scratchpad.as_bytes().as_ptr());

            assert_eq!(
                actual.r, expected.r,
                "Diferencia en dst={dst}, src={src}, modifier={modifier}, immediate={immediate:#x}"
            );

            println!(
                "OK IADD_M dst={} src={} modifier={} address={:#x}",
                dst, src, modifier, address
            );
        }
    }

    #[test]
    fn jit_iadd_matches_rust() {
        let mut jit = DeephashJit::new().unwrap();
        let function = jit.compile_iadd().unwrap();

        let mut registers = RegisterFile::new();

        registers.r[0] = 100;
        registers.r[1] = 250;

        // SAFETY: La función JIT recibe un puntero válido
        // a RegisterFile y ejecuta r0 += r1.
        unsafe {
            let execute: extern "C" fn(*mut RegisterFile) = std::mem::transmute(function);

            execute(&mut registers);
        }

        assert_eq!(registers.r[0], 350);
        assert_eq!(registers.r[1], 250);
    }
}

#[cfg(test)]
mod integer_differential_tests {
    use super::*;
    use crate::vm::execute::execute_integer_instruction;
    use crate::vm::opcodes::{VmOpcode, decode_opcode};

    fn find_opcode(target: VmOpcode) -> u8 {
        (0..=255u8)
            .find(|&opcode| decode_opcode(opcode) == target)
            .expect("Opcode no encontrado")
    }

    fn instruction(
        opcode: VmOpcode,
        dst: u8,
        src: u8,
        modifier: u8,
        immediate: u32,
    ) -> VmInstruction {
        VmInstruction {
            opcode: find_opcode(opcode),
            dst,
            src,
            modifier,
            immediate,
        }
    }

    #[test]
    fn jit_integer_sequence_matches_interpreter() {
        let instructions = [
            instruction(VmOpcode::IaddRs, 0, 1, 8, 0),
            instruction(VmOpcode::ImulR, 0, 2, 0, 0),
            instruction(VmOpcode::IxorR, 0, 3, 0, 0),
            instruction(VmOpcode::IsubR, 4, 0, 0, 0),
            instruction(VmOpcode::InegR, 5, 0, 0, 0),
            instruction(VmOpcode::IaddRs, 5, 1, 4, 0xffff_fffe),
            instruction(VmOpcode::ImulR, 6, 6, 0, 7),
            instruction(VmOpcode::IxorR, 7, 7, 0, 0xffff_ffff),
        ];

        let mut expected = RegisterFile::new();

        expected.r = [100, 25, 7, 0xdeadbeef, 900, 123, 11, 0xabcdef];

        let mut actual = expected;

        for &instruction in &instructions {
            execute_integer_instruction(&mut expected, instruction).unwrap();
        }

        let mut jit = DeephashJit::new().unwrap();

        let id = jit.compile_integer_sequence(&instructions).unwrap();
        let function = jit.finalize_integer_sequences(&[id]).unwrap()[0];

        unsafe {
            let execute: extern "C" fn(*mut RegisterFile) = std::mem::transmute(function);

            execute(&mut actual);
        }

        assert_eq!(
            actual.r, expected.r,
            "Los registros JIT no coinciden con el intérprete"
        );

        println!("JIT INTEGER: 8 instrucciones coinciden con intérprete");
        println!("REGISTROS: {:?}", actual.r);
    }
}

#[cfg(test)]
mod jit_stress_tests {
    use super::*;
    use crate::vm::execute::execute_integer_instruction;
    use crate::vm::opcodes::{VmOpcode, decode_opcode};

    fn opcode_byte(target: VmOpcode) -> u8 {
        (0..=255u8)
            .find(|&value| decode_opcode(value) == target)
            .unwrap()
    }

    #[test]
    fn jit_10000_differential_cases() {
        let operations = [
            VmOpcode::IaddRs,
            VmOpcode::IsubR,
            VmOpcode::ImulR,
            VmOpcode::IxorR,
            VmOpcode::InegR,
        ];

        let mut instructions = Vec::new();

        for i in 0..128u32 {
            let opcode = operations[(i as usize) % operations.len()];

            instructions.push(VmInstruction {
                opcode: opcode_byte(opcode),
                dst: (i % 8) as u8,
                src: ((i * 3 + 1) % 8) as u8,
                modifier: (i * 7) as u8,
                immediate: i.wrapping_mul(0x9e3779b9),
            });
        }

        let mut jit = DeephashJit::new().unwrap();
        let id = jit.compile_integer_sequence(&instructions).unwrap();
        let function = jit.finalize_integer_sequences(&[id]).unwrap()[0];

        let execute: extern "C" fn(*mut RegisterFile) = unsafe { std::mem::transmute(function) };

        let mut seed = 0x123456789abcdef0u64;

        for case in 0..10_000 {
            let mut expected = RegisterFile::new();

            for register in &mut expected.r {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                *register = seed;
            }

            let mut actual = expected;

            for &instruction in &instructions {
                execute_integer_instruction(&mut expected, instruction).unwrap();
            }

            execute(&mut actual);

            assert_eq!(actual.r, expected.r, "Diferencia en caso {}", case);
        }

        println!(
            "DEEPHASH JIT: 10,000 casos x 128 instrucciones = 1,280,000 ejecuciones verificadas"
        );
    }
}

#[cfg(test)]
mod jit_rotation_tests {
    use super::*;
    use crate::vm::execute::execute_integer_instruction;
    use crate::vm::opcodes::{VmOpcode, decode_opcode};

    fn opcode_byte(target: VmOpcode) -> u8 {
        (0..=255u8)
            .find(|&value| decode_opcode(value) == target)
            .unwrap()
    }

    #[test]
    fn jit_rotations_and_swap_match_interpreter() {
        let operations = [VmOpcode::IrorR, VmOpcode::IrolR, VmOpcode::IswapR];

        let mut instructions = Vec::new();

        for i in 0..96u32 {
            instructions.push(VmInstruction {
                opcode: opcode_byte(operations[(i as usize) % 3]),
                dst: (i % 8) as u8,
                src: if i % 4 == 0 {
                    (i % 8) as u8
                } else {
                    ((i + 3) % 8) as u8
                },
                modifier: 0,
                immediate: i.wrapping_mul(0x9e3779b9),
            });
        }

        let mut jit = DeephashJit::new().unwrap();
        let id = jit.compile_integer_sequence(&instructions).unwrap();
        let function = jit.finalize_integer_sequences(&[id]).unwrap()[0];

        // SAFETY: la función compilada recibe un puntero válido a
        // RegisterFile y el módulo JIT permanece vivo.
        let execute: extern "C" fn(*mut RegisterFile) = unsafe { std::mem::transmute(function) };

        let mut seed = 0xabcdef1234567890u64;

        for case in 0..10_000 {
            let mut expected = RegisterFile::new();

            for register in &mut expected.r {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                *register = seed;
            }

            let mut actual = expected;

            for &instruction in &instructions {
                execute_integer_instruction(&mut expected, instruction).unwrap();
            }

            execute(&mut actual);

            assert_eq!(actual.r, expected.r, "Diferencia JIT en caso {}", case);
        }

        println!("JIT ROTATIONS/SWAP: 960,000 ejecuciones por motor, sin diferencias");
    }
}

#[cfg(test)]
mod jit_mulhi_tests {
    use super::*;
    use crate::vm::execute::execute_integer_instruction;
    use crate::vm::opcodes::{VmOpcode, decode_opcode};

    fn opcode_byte(target: VmOpcode) -> u8 {
        (0..=255u8)
            .find(|&value| decode_opcode(value) == target)
            .unwrap()
    }

    #[test]
    fn jit_mulhi_matches_interpreter() {
        let operations = [VmOpcode::ImulhR, VmOpcode::IsmulhR];

        let mut instructions = Vec::new();

        for i in 0..128u32 {
            instructions.push(VmInstruction {
                opcode: opcode_byte(operations[(i as usize) % 2]),
                dst: (i % 8) as u8,
                src: ((i * 5 + 3) % 8) as u8,
                modifier: 0,
                immediate: 0,
            });
        }

        let mut jit = DeephashJit::new().unwrap();
        let id = jit.compile_integer_sequence(&instructions).unwrap();
        let function = jit.finalize_integer_sequences(&[id]).unwrap()[0];

        // SAFETY: la función JIT usa un puntero válido y
        // el módulo permanece vivo durante la ejecución.
        let execute: extern "C" fn(*mut RegisterFile) = unsafe { std::mem::transmute(function) };

        let mut seed = 0x123456789abcdef0u64;

        for case in 0..10_000 {
            let mut expected = RegisterFile::new();

            for register in &mut expected.r {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                *register = seed;
            }

            let mut actual = expected;

            for &instruction in &instructions {
                execute_integer_instruction(&mut expected, instruction).unwrap();
            }

            execute(&mut actual);

            assert_eq!(actual.r, expected.r, "Diferencia MULHI en caso {}", case);
        }

        println!("JIT MULHI: 1,280,000 ejecuciones por motor verificadas");
    }
}

#[cfg(test)]
mod jit_rcp_tests {
    use super::*;
    use crate::vm::execute::execute_integer_instruction;
    use crate::vm::opcodes::{VmOpcode, decode_opcode};

    #[test]
    fn jit_rcp_matches_interpreter() {
        let opcode = (0..=255u8)
            .find(|&value| decode_opcode(value) == VmOpcode::ImulRcp)
            .unwrap();

        let divisors = [
            0u32, 1, 2, 3, 4, 5, 7, 8, 9, 11, 16, 31, 64, 127, 255, 256, 257, 65535, 65536, 65537,
            0x7fffffff, 0x80000000, 0xfffffffe, 0xffffffff,
        ];

        let instructions: Vec<VmInstruction> = divisors
            .iter()
            .enumerate()
            .map(|(i, &divisor)| VmInstruction {
                opcode,
                dst: (i % 8) as u8,
                src: 0,
                modifier: 0,
                immediate: divisor,
            })
            .collect();

        let mut jit = DeephashJit::new().unwrap();
        let id = jit.compile_integer_sequence(&instructions).unwrap();
        let function = jit.finalize_integer_sequences(&[id]).unwrap()[0];

        // SAFETY: el JIT permanece vivo y la función recibe
        // un puntero válido a RegisterFile.
        let execute: extern "C" fn(*mut RegisterFile) = unsafe { std::mem::transmute(function) };

        let mut seed = 0x123456789abcdef0u64;

        for case in 0..10_000 {
            let mut expected = RegisterFile::new();

            for register in &mut expected.r {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                *register = seed;
            }

            let mut actual = expected;

            for &instruction in &instructions {
                execute_integer_instruction(&mut expected, instruction).unwrap();
            }

            execute(&mut actual);

            assert_eq!(actual.r, expected.r, "Diferencia IMUL_RCP en caso {}", case);
        }

        println!("JIT IMUL_RCP: 240,000 ejecuciones por motor verificadas");
    }
}

#[cfg(test)]
mod jit_multiblock_tests {
    use super::*;

    #[test]
    fn jit_compiles_multiple_blocks() {
        let mut jit = DeephashJit::new().unwrap();

        let block1 = [VmInstruction {
            opcode: 0,
            dst: 0,
            src: 1,
            modifier: 0,
            immediate: 0,
        }];

        let block2 = [VmInstruction {
            opcode: 0,
            dst: 2,
            src: 3,
            modifier: 0,
            immediate: 0,
        }];

        let id1 = jit.compile_integer_sequence(&block1).unwrap();
        let id2 = jit.compile_integer_sequence(&block2).unwrap();

        let pointers = jit.finalize_integer_sequences(&[id1, id2]).unwrap();

        let function1 = pointers[0];
        let function2 = pointers[1];

        assert_ne!(function1, function2);

        let mut registers = RegisterFile::new();
        registers.r[0] = 10;
        registers.r[1] = 20;
        registers.r[2] = 30;
        registers.r[3] = 40;

        // SAFETY: ambas funciones usan la firma
        // extern "C" fn(*mut RegisterFile).
        unsafe {
            let execute1: extern "C" fn(*mut RegisterFile) = std::mem::transmute(function1);

            let execute2: extern "C" fn(*mut RegisterFile) = std::mem::transmute(function2);

            execute1(&mut registers);
            execute2(&mut registers);
        }

        assert_eq!(registers.r[0], 30);
        assert_eq!(registers.r[2], 70);

        println!("JIT MULTIBLOCK: 2 funciones compiladas y ejecutadas");
    }
}
