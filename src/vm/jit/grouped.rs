use cranelift_codegen::ir::{AbiParam, InstBuilder, MemFlagsData, types};
use cranelift_frontend::FunctionBuilder;
use cranelift_module::{FuncId, Linkage, Module};

use crate::vm::instruction::VmInstruction;
use crate::vm::opcodes::{VmOpcode, decode_opcode};

use super::{DeephashJit, integer, memory};

impl DeephashJit {
    pub fn compile_grouped_sequence(
        &mut self,
        groups: &[Vec<VmInstruction>],
    ) -> Result<FuncId, String> {
        if groups.is_empty() || groups.len() > 64 {
            return Err("El grupo debe contener entre 1 y 64 bloques".into());
        }

        if groups.iter().any(|group| group.is_empty()) {
            return Err("No se permiten bloques vacíos".into());
        }

        let ir_start = std::time::Instant::now();
        self.module.clear_context(&mut self.context);

        let pointer = self.module.target_config().pointer_type();

        self.context
            .func
            .signature
            .params
            .push(AbiParam::new(pointer));
        self.context
            .func
            .signature
            .params
            .push(AbiParam::new(pointer));
        self.context
            .func
            .signature
            .params
            .push(AbiParam::new(types::I64));

        let frontend_config = self.module.target_config();

        {
            let mut builder =
                FunctionBuilder::new(&mut self.context.func, &mut self.builder_context);

            let entry = builder.create_block();
            builder.append_block_params_for_function_params(entry);
            builder.switch_to_block(entry);

            let registers = builder.block_params(entry)[0];
            let scratchpad = builder.block_params(entry)[1];
            let selector = builder.block_params(entry)[2];

            let exit = builder.create_block();
            let native_blocks: Vec<_> = (0..groups.len()).map(|_| builder.create_block()).collect();

            // V7.2: permitir comparar el despachador anterior con el binario.
            // LINEAR conserva la ruta original para benchmarks A/B.
            let dispatch_mode = std::env::var("DEEPHASH_JIT_DISPATCH")
                .unwrap_or_else(|_| "linear".to_string());
            match dispatch_mode.as_str() {
                "linear" => {
                    let mut dispatch = entry;
                    for (index, &target) in native_blocks.iter().enumerate() {
                        if index != 0 {
                            builder.switch_to_block(dispatch);
                        }
                        let next = builder.create_block();
                        let expected = builder.ins().iconst(types::I64, index as i64);
                        let matches = builder.ins().icmp(
                            cranelift_codegen::ir::condcodes::IntCC::Equal,
                            selector,
                            expected,
                        );
                        builder.ins().brif(matches, target, &[], next, &[]);
                        dispatch = next;
                    }
                    builder.switch_to_block(dispatch);
                    builder.ins().jump(exit, &[]);
                }
                "binary" => {
                    use cranelift_codegen::ir::condcodes::IntCC;
                    // Un selector inválido debe salir sin ejecutar instrucciones.
                    let bound = builder.ins().iconst(types::I64, groups.len() as i64);
                    let invalid = builder.ins().icmp(
                        IntCC::UnsignedGreaterThanOrEqual,
                        selector,
                        bound,
                    );
                    let root = builder.create_block();
                    builder.ins().brif(invalid, exit, &[], root, &[]);

                    // Construcción iterativa: profundidad O(log2(N)), sin recursión.
                    let mut pending = vec![(root, 0usize, groups.len())];
                    while let Some((node, start, end)) = pending.pop() {
                        builder.switch_to_block(node);
                        if end - start == 1 {
                            builder.ins().jump(native_blocks[start], &[]);
                        } else {
                            let mid = start + (end - start) / 2;
                            let left = builder.create_block();
                            let right = builder.create_block();
                            let threshold = builder.ins().iconst(types::I64, mid as i64);
                            let lower = builder.ins().icmp(
                                IntCC::UnsignedLessThan,
                                selector,
                                threshold,
                            );
                            builder.ins().brif(lower, left, &[], right, &[]);
                            pending.push((right, mid, end));
                            pending.push((left, start, mid));
                        }
                    }
                }
                other => return Err(format!("DEEPHASH_JIT_DISPATCH no válido: {other}")),
            }

            for (index, group) in groups.iter().enumerate() {
                builder.switch_to_block(native_blocks[index]);

                for instruction in group {
                    let opcode = decode_opcode(instruction.opcode);

                    if matches!(
                        opcode,
                        VmOpcode::IaddM | VmOpcode::IsubM | VmOpcode::IxorM | VmOpcode::ImulM
                    ) {
                        memory::emit_iadd_m(
                            &mut builder,
                            registers,
                            scratchpad,
                            *instruction,
                            opcode,
                        )?;
                    } else {
                        integer::emit_integer_instruction(
                            &mut builder,
                            registers,
                            *instruction,
                            opcode,
                        )?;
                    }
                }

                builder.ins().jump(exit, &[]);
            }

            builder.switch_to_block(exit);
            builder.ins().return_(&[]);

            builder.seal_all_blocks();
            builder.finalize(frontend_config);
        }

        let ir_ms = ir_start.elapsed().as_secs_f64() * 1000.0;
        let native_start = std::time::Instant::now();

        let name = format!("deephash_jit_grouped_{}", self.next_function_id);
        self.next_function_id += 1;

        let id = self
            .module
            .declare_function(&name, Linkage::Local, &self.context.func.signature)
            .map_err(|e| e.to_string())?;

        self.module
            .define_function(id, &mut self.context)
            .map_err(|e| e.to_string())?;

        let native_ms = native_start.elapsed().as_secs_f64() * 1000.0;
        if std::env::var("DEEPHASH_JIT_PROFILE").as_deref() == Ok("1") {
            eprintln!(
                "JIT_GROUP_DETAIL groups={} ir_ms={:.3} native_ms={:.3}",
                groups.len(), ir_ms, native_ms
            );
        }

        self.module.clear_context(&mut self.context);

        Ok(id)
    }
}
