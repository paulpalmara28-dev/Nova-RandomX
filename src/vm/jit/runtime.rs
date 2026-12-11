use super::DeephashJit;
use super::blocks::{BlockMap, build_block_map};

use crate::vm::compiler::CompiledInstruction;
use crate::vm::instruction::VmInstruction;
use crate::vm::registers::RegisterFile;

type JitFunction = extern "C" fn(*mut RegisterFile);
type MixedJitFunction = extern "C" fn(*mut RegisterFile, *const u8);
type GroupedJitFunction = extern "C" fn(*mut RegisterFile, *const u8, u64);

enum NativeBlock {
    Integer(JitFunction),
    Mixed(MixedJitFunction),
    Grouped(GroupedJitFunction, u64),
}

pub struct JitRuntime {
    // Mantiene viva la memoria ejecutable de Cranelift.
    _jit: DeephashJit,
    map: BlockMap,
    functions: Vec<NativeBlock>,
    source_instructions: Vec<VmInstruction>,
}

impl JitRuntime {
    pub fn new(compiled: &[CompiledInstruction]) -> Result<Self, String> {
        let profile = std::env::var("DEEPHASH_JIT_PROFILE").as_deref() == Ok("1");
        let total_start = std::time::Instant::now();

        let map_start = std::time::Instant::now();
        let map = build_block_map(compiled);
        let map_ms = map_start.elapsed().as_secs_f64() * 1000.0;
        let init_start = std::time::Instant::now();
        let mut jit = DeephashJit::new()?;
        let init_ms = init_start.elapsed().as_secs_f64() * 1000.0;
        let compile_start = std::time::Instant::now();
        let group_size = match std::env::var("DEEPHASH_JIT_GROUP")
            .unwrap_or_else(|_| "1".into())
            .as_str()
        {
            "1" => 1usize,
            "2" => 2usize,
            "4" => 4usize,
            "8" => 8usize,
            "16" => 16usize,
            "32" => 32usize,
            "64" => 64usize,
            "128" => 128usize,
            "256" => 256usize,
            other => return Err(format!("DEEPHASH_JIT_GROUP no válido: {other}")),
        };

        let mut ids = Vec::with_capacity(map.blocks.len());
        let mut mixed_flags = Vec::with_capacity(map.blocks.len());

        let mut grouped_selectors = Vec::new();

        if group_size == 1 {
            for block in &map.blocks {
                let instructions: Vec<_> = compiled[block.start..block.end]
                    .iter()
                    .map(|entry| entry.instruction)
                    .collect();

                let is_mixed = instructions.iter().any(|instruction| {
                    matches!(
                        crate::vm::opcodes::decode_opcode(instruction.opcode),
                        crate::vm::opcodes::VmOpcode::IaddM
                            | crate::vm::opcodes::VmOpcode::IxorM
                            | crate::vm::opcodes::VmOpcode::IsubM
                            | crate::vm::opcodes::VmOpcode::ImulM
                    )
                });

                let id = if is_mixed {
                    jit.compile_mixed_sequence(&instructions)?
                } else {
                    jit.compile_integer_sequence(&instructions)?
                };

                ids.push(id);
                mixed_flags.push(is_mixed);
            }
        } else {
            for chunk in map.blocks.chunks(group_size) {
                let groups: Vec<Vec<VmInstruction>> = chunk
                    .iter()
                    .map(|block| {
                        compiled[block.start..block.end]
                            .iter()
                            .map(|entry| entry.instruction)
                            .collect()
                    })
                    .collect();

                let id = jit.compile_grouped_sequence(&groups)?;
                ids.push(id);

                for selector in 0..groups.len() {
                    grouped_selectors.push(selector as u64);
                }
            }
        }

        let compile_ms = compile_start.elapsed().as_secs_f64() * 1000.0;
        let finalize_start = std::time::Instant::now();
        let pointers = jit.finalize_integer_sequences(&ids)?;
        let finalize_ms = finalize_start.elapsed().as_secs_f64() * 1000.0;

        if profile {
            eprintln!(
                "JIT_PROFILE_STAGE blocks={} map_ms={:.3} init_ms={:.3} compile_ms={:.3} finalize_ms={:.3} elapsed_ms={:.3}",
                map.blocks.len(),
                map_ms,
                init_ms,
                compile_ms,
                finalize_ms,
                total_start.elapsed().as_secs_f64() * 1000.0
            );
        }

        let functions: Vec<NativeBlock> = if group_size == 1 {
            pointers
                .into_iter()
                .zip(mixed_flags)
                .map(|(pointer, is_mixed)| {
                    if is_mixed {
                        NativeBlock::Mixed(unsafe { std::mem::transmute(pointer) })
                    } else {
                        NativeBlock::Integer(unsafe { std::mem::transmute(pointer) })
                    }
                })
                .collect()
        } else {
            let mut functions = Vec::with_capacity(map.blocks.len());

            for (pointer, chunk) in pointers
                .into_iter()
                .zip(grouped_selectors.chunks(group_size))
            {
                let function: GroupedJitFunction = unsafe { std::mem::transmute(pointer) };

                for &selector in chunk {
                    functions.push(NativeBlock::Grouped(function, selector));
                }
            }

            functions
        };

        Ok(Self {
            _jit: jit,
            map,
            functions,
            source_instructions: compiled.iter().map(|entry| entry.instruction).collect(),
        })
    }

    pub fn matches_program(&self, compiled: &[CompiledInstruction]) -> bool {
        self.source_instructions.len() == compiled.len()
            && self
                .source_instructions
                .iter()
                .zip(compiled.iter())
                .all(|(a, b)| {
                    a.opcode == b.instruction.opcode
                        && a.dst == b.instruction.dst
                        && a.src == b.instruction.src
                        && a.modifier == b.instruction.modifier
                        && a.immediate == b.instruction.immediate
                })
    }

    pub fn execute_block(
        &self,
        pc: usize,
        remaining_steps: usize,
        registers: &mut RegisterFile,
    ) -> Option<usize> {
        let block_id = self.map.block_at_pc.get(pc).copied().flatten()?;
        let block = self.map.blocks[block_id];

        // No ejecutar desde mitad de un bloque.
        if pc != block.start {
            return None;
        }

        let length = block.end - block.start;

        // No sobrepasar max_steps.
        if length > remaining_steps {
            return None;
        }

        match self.functions[block_id] {
            NativeBlock::Integer(function) => function(registers),
            NativeBlock::Mixed(_) | NativeBlock::Grouped(_, _) => return None,
        }

        Some(length)
    }

    pub fn execute_block_with_scratchpad(
        &self,
        pc: usize,
        remaining_steps: usize,
        registers: &mut RegisterFile,
        scratchpad: &crate::vm::scratchpad::Scratchpad,
    ) -> Option<usize> {
        let block_id = self.map.block_at_pc.get(pc).copied().flatten()?;
        let block = self.map.blocks[block_id];

        if pc != block.start {
            return None;
        }

        let length = block.end - block.start;

        if length > remaining_steps {
            return None;
        }

        match self.functions[block_id] {
            NativeBlock::Integer(function) => function(registers),
            NativeBlock::Mixed(function) => function(registers, scratchpad.as_bytes().as_ptr()),
            NativeBlock::Grouped(function, selector) => {
                function(registers, scratchpad.as_bytes().as_ptr(), selector)
            }
        }

        Some(length)
    }

    pub fn block_count(&self) -> usize {
        self.map.blocks.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vm::compiler::compile_program;
    use crate::vm::instruction::VmInstruction;
    use crate::vm::opcodes::{VmOpcode, decode_opcode};

    fn opcode_for(target: VmOpcode) -> u8 {
        (0..=255u8)
            .find(|&byte| decode_opcode(byte) == target)
            .unwrap()
    }

    #[test]
    fn runtime_executes_blocks_and_respects_limits() {
        let operations = [
            VmOpcode::IaddRs,
            VmOpcode::IaddRs,
            VmOpcode::FswapR,
            VmOpcode::IaddRs,
        ];

        let instructions: Vec<VmInstruction> = operations
            .iter()
            .map(|&opcode| VmInstruction {
                opcode: opcode_for(opcode),
                dst: 0,
                src: 1,
                modifier: 0,
                immediate: 0,
            })
            .collect();

        let compiled = compile_program(&instructions).unwrap();
        let runtime = JitRuntime::new(&compiled).unwrap();

        assert_eq!(runtime.block_count(), 2);

        let mut registers = RegisterFile::new();
        let scratchpad = crate::vm::scratchpad::Scratchpad::new();
        registers.r[0] = 10;
        registers.r[1] = 5;

        // No debe ejecutar un bloque de dos instrucciones
        // si solo queda presupuesto para una.
        assert_eq!(
            runtime.execute_block_with_scratchpad(0, 1, &mut registers, &scratchpad),
            None
        );

        assert_eq!(registers.r[0], 10);

        // Ejecutar primer bloque.
        assert_eq!(
            runtime.execute_block_with_scratchpad(0, 2, &mut registers, &scratchpad),
            Some(2)
        );

        assert_eq!(registers.r[0], 20);

        // No se puede entrar por mitad del primer bloque.
        assert_eq!(
            runtime.execute_block_with_scratchpad(1, 10, &mut registers, &scratchpad),
            None
        );

        // Ejecutar segundo bloque.
        assert_eq!(
            runtime.execute_block_with_scratchpad(3, 1, &mut registers, &scratchpad),
            Some(1)
        );

        assert_eq!(registers.r[0], 25);

        println!("JIT RUNTIME: bloques, límites y PC verificados");
    }
}
