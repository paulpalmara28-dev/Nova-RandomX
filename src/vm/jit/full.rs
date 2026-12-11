use crate::memory::argon2d::Argon2Block;
use crate::memory::dataset::{PreparedSuperscalarProgram, SUPERSCALAR_ADDS, SUPERSCALAR_MUL0};
use crate::randomx::full_dataset::{DATASET_BASE_SIZE, DATASET_EXTRA_SIZE, DATASET_TOTAL_ITEMS};
use crate::randomx::iteration::RANDOMX_V1_ITERATIONS;
use crate::randomx::light_dataset::RANDOMX_CACHE_BLOCKS;
use crate::randomx::vm::VmConfiguration;
use crate::vm::compiler::CompiledInstruction;
use crate::vm::control::STORE_L3_CONDITION;
use crate::vm::fpu::{DYNAMIC_MANTISSA_MASK, FSCAL_MASK};
use crate::vm::opcodes::VmOpcode;
use crate::vm::registers::RegisterFile;
use crate::vm::scratchpad::{
    SCRATCHPAD_L1_MASK, SCRATCHPAD_L2_MASK, SCRATCHPAD_L3_MASK, SCRATCHPAD_L3_SIZE, Scratchpad,
};
use crate::vm::sse2::RANDOMX_MXCSR_DEFAULT;

use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::{Linkage, Module, default_libcall_names};
use std::sync::Mutex;

use super::code_page::ReusableCode;

type ProgramFn = unsafe extern "sysv64" fn(*mut RegisterFile, *mut u8, u32, *const u64) -> u32;
type FullLoopFn =
    unsafe extern "sysv64" fn(*mut RegisterFile, *mut u8, u32, *const u64, *const [u64; 8]) -> u32;

pub(crate) struct FullProgram {
    execute: ProgramFn,
    _code: ExecutableCode,
    constants: [u64; 6],
}

impl FullProgram {
    pub(crate) fn new(program: &[CompiledInstruction], e_masks: [u64; 2]) -> Result<Self, String> {
        let (code, entry) = ExecutableCode::new(&emit_program(program))?;
        // The emitted function implements ProgramFn and code owns its executable mapping.
        let execute = unsafe { std::mem::transmute::<*const u8, ProgramFn>(entry) };
        Ok(Self {
            execute,
            _code: code,
            constants: program_constants(e_masks),
        })
    }

    pub(crate) fn run(
        &self,
        registers: &mut RegisterFile,
        scratchpad: &mut Scratchpad,
        mode: u32,
    ) -> u32 {
        debug_assert!(mode < 4);
        // Every scratchpad address is aligned and masked. The generated function saves
        // the System V callee-saved registers it uses and restores the caller's MXCSR.
        unsafe {
            (self.execute)(
                registers,
                scratchpad.as_bytes_mut().as_mut_ptr(),
                mode,
                self.constants.as_ptr(),
            )
        }
    }
}

pub(crate) struct FullLoop {
    execute: FullLoopFn,
    _code: ReusableCode,
    constants: [u64; 6],
}

impl FullLoop {
    pub(crate) fn new(
        program: &[CompiledInstruction],
        config: &VmConfiguration,
    ) -> Result<Self, String> {
        if config.dataset_offset > DATASET_EXTRA_SIZE as u64
            || config.read_regs.iter().any(|&register| register >= 8)
        {
            return Err("Configuración VM inválida para el dataset completo".into());
        }
        let (code, entry) = ReusableCode::new(&emit_full_loop(program, config))
            .map_err(|error| format!("No se pudo publicar el JIT Full: {error}"))?;
        // The emitted function implements FullLoopFn and code owns its executable mapping.
        let execute = unsafe { std::mem::transmute::<*const u8, FullLoopFn>(entry) };
        Ok(Self {
            execute,
            _code: code,
            constants: program_constants(config.e_masks),
        })
    }

    pub(crate) fn run(
        &self,
        registers: &mut RegisterFile,
        scratchpad: &mut Scratchpad,
        mode: u32,
        dataset: &[[u64; 8]],
    ) -> u32 {
        assert_eq!(dataset.len(), DATASET_TOTAL_ITEMS);
        debug_assert!(mode < 4);
        // Both memory addresses are masked and the dataset offset is checked at compilation.
        unsafe {
            (self.execute)(
                registers,
                scratchpad.as_bytes_mut().as_mut_ptr(),
                mode,
                self.constants.as_ptr(),
                dataset.as_ptr(),
            )
        }
    }
}

fn program_constants(e_masks: [u64; 2]) -> [u64; 6] {
    [
        FSCAL_MASK,
        FSCAL_MASK,
        DYNAMIC_MANTISSA_MASK,
        DYNAMIC_MANTISSA_MASK,
        e_masks[0],
        e_masks[1],
    ]
}

// Reuse Cranelift's executable memory manager and W^X transition without running its
// optimizer or register allocator. Function pointers never escape their owning runtime.
struct ExecutableCode {
    // The module is only accessed under exclusive ownership. Mutex allows the
    // immutable entry point and its lifetime owner to be shared with workers.
    module: Mutex<Option<JITModule>>,
}

impl ExecutableCode {
    fn new(bytes: &[u8]) -> Result<(Self, *const u8), String> {
        let builder = JITBuilder::new(default_libcall_names()).map_err(|err| err.to_string())?;
        let module = JITModule::new(builder);
        let mut code = Self {
            module: Mutex::new(Some(module)),
        };
        let module = code.module.get_mut().unwrap().as_mut().unwrap();
        let id = module
            .declare_function("randomx_native", Linkage::Local, &module.make_signature())
            .map_err(|err| err.to_string())?;
        module
            .define_function_bytes(id, 16, bytes, &[])
            .map_err(|err| err.to_string())?;
        module
            .finalize_definitions()
            .map_err(|err| err.to_string())?;
        let entry = module.get_finalized_function(id);
        Ok((code, entry))
    }
}

impl Drop for ExecutableCode {
    fn drop(&mut self) {
        // The mapping has no outstanding callers when its owner is dropped.
        unsafe { self.module.get_mut().unwrap().take().unwrap().free_memory() }
    }
}

const RAX: u8 = 0;
const RCX: u8 = 1;
const RDX: u8 = 2;
const RBX: u8 = 3;
const RSP: u8 = 4;
const RSI: u8 = 6;
const RDI: u8 = 7;

const XMM_TEMP: u8 = 12;
const XMM_SCALE: u8 = 13;
const XMM_MANTISSA: u8 = 14;
const XMM_EXPONENT: u8 = 15;

const F_OFFSET: i32 = std::mem::offset_of!(RegisterFile, f) as i32;
const A_OFFSET: i32 = std::mem::offset_of!(RegisterFile, a) as i32;
const _: () = assert!(
    std::mem::offset_of!(RegisterFile, e) as i32 == F_OFFSET + 64 && A_OFFSET == F_OFFSET + 128
);

const MOV: &[u8] = &[0x8b];
const ADD: &[u8] = &[0x03];
const SUB: &[u8] = &[0x2b];
const XOR: &[u8] = &[0x33];
const IMUL: &[u8] = &[0x0f, 0xaf];

#[derive(Clone, Copy)]
enum Operand {
    Register(u8),
    Memory {
        base: u8,
        index: Option<(u8, u8)>,
        displacement: i32,
    },
}

use Operand::{Memory, Register};

fn mem(base: u8, displacement: i32) -> Operand {
    Memory {
        base,
        index: None,
        displacement,
    }
}

fn indexed(base: u8, index: u8, shift: u8, displacement: i32) -> Operand {
    Memory {
        base,
        index: Some((index, shift)),
        displacement,
    }
}

struct Emitter(Vec<u8>);

impl Emitter {
    fn bytes(&mut self, bytes: &[u8]) {
        self.0.extend_from_slice(bytes);
    }

    fn byte(&mut self, byte: u8) {
        self.0.push(byte);
    }

    fn imm32(&mut self, value: u32) {
        self.bytes(&value.to_le_bytes());
    }

    // Legacy prefixes precede REX, then opcode, ModRM, SIB and displacement.
    // Memory operands always have a base and can have a scaled index.
    fn op(&mut self, prefix: &[u8], wide: bool, opcode: &[u8], reg: u8, rm: Operand) {
        let (base, index) = match rm {
            Register(base) => (base, 0),
            Memory { base, index, .. } => (base, index.map_or(0, |(index, _)| index)),
        };
        self.bytes(prefix);
        let rex =
            0x40 | (u8::from(wide) << 3) | ((reg >> 3) << 2) | ((index >> 3) << 1) | (base >> 3);
        if rex != 0x40 {
            self.byte(rex);
        }
        self.bytes(opcode);
        let reg = (reg & 7) << 3;
        match rm {
            Register(rm) => self.byte(0xc0 | reg | (rm & 7)),
            Memory {
                base,
                index,
                displacement,
            } => {
                let base = base & 7;
                let mode = if displacement == 0 && base != 5 {
                    0
                } else if i8::try_from(displacement).is_ok() {
                    1
                } else {
                    2
                };
                let sib = index.is_some() || base == 4;
                self.byte((mode << 6) | reg | if sib { 4 } else { base });
                if sib {
                    let (index, shift) = index.unwrap_or((4, 0));
                    self.byte((shift << 6) | ((index & 7) << 3) | base);
                }
                match mode {
                    1 => self.byte(displacement as u8),
                    2 => self.imm32(displacement as u32),
                    _ => {}
                }
            }
        }
    }

    fn integer(&mut self, opcode: &[u8], dst: u8, src: Operand) {
        self.op(&[], true, opcode, dst, src);
    }

    fn alu_imm(&mut self, wide: bool, operation: u8, dst: u8, value: u32) {
        let short = i8::try_from(value as i32).is_ok();
        self.op(
            &[],
            wide,
            &[if short { 0x83 } else { 0x81 }],
            operation,
            Register(dst),
        );
        if short {
            self.byte(value as u8);
        } else {
            self.imm32(value);
        }
    }

    fn mov_imm64(&mut self, dst: u8, value: u64) {
        self.bytes(&[0x48 | (dst >> 3), 0xb8 | (dst & 7)]);
        self.bytes(&value.to_le_bytes());
    }

    fn packed(&mut self, opcode: u8, dst: u8, src: Operand) {
        self.op(&[0x66], false, &[0x0f, opcode], dst, src);
    }

    fn rotate(&mut self, operation: u8, dst: u8, src: u8, immediate: u32) {
        if dst == src {
            self.integer(&[0xc1], operation, Register(dst));
            self.byte((immediate & 63) as u8);
        } else {
            self.op(&[], false, MOV, RCX, Register(src));
            self.integer(&[0xd3], operation, Register(dst));
        }
    }

    fn mul_high(&mut self, dst: u8, src: Operand, signed: bool) {
        self.integer(MOV, RAX, Register(dst));
        self.integer(&[0xf7], if signed { 5 } else { 4 }, src);
        self.integer(MOV, dst, Register(RDX));
    }

    fn scratch(&mut self, index: u8, base: Option<u8>, immediate: u32, mask: usize) -> Operand {
        if let Some(base) = base {
            self.op(&[], false, &[0x8d], index, mem(base, immediate as i32));
            self.alu_imm(false, 4, index, mask as u32);
            indexed(RSI, index, 0, 0)
        } else {
            mem(RSI, (immediate as usize & mask) as i32)
        }
    }

    fn jump_if(&mut self, condition: u8, target: usize) {
        self.bytes(&[0x0f, condition]);
        let displacement = target as i32 - (self.0.len() as i32 + 4);
        self.imm32(displacement as u32);
    }

    fn mxcsr(&mut self, operation: u8, offset: i32) {
        self.op(&[], false, &[0x0f, 0xae], operation, mem(RSP, offset));
    }

    fn set_rounding(&mut self) {
        // EDX contains only the two rounding bits.
        self.bytes(&[0xc1, 0xe2, 13]); // shl edx, 13
        self.alu_imm(false, 1, RDX, RANDOMX_MXCSR_DEFAULT);
        self.op(&[], false, &[0x89], RDX, mem(RSP, 4));
        self.mxcsr(2, 4); // ldmxcsr
    }

    fn save_vm_gprs(&mut self) {
        self.bytes(&[0x41, 0x54, 0x41, 0x55, 0x41, 0x56, 0x41, 0x57]);
    }

    fn restore_vm_gprs(&mut self) {
        self.bytes(&[0x41, 0x5f, 0x41, 0x5e, 0x41, 0x5d, 0x41, 0x5c]);
    }
}

fn scratch_mask(modifier: u8) -> usize {
    if modifier & 3 != 0 {
        SCRATCHPAD_L1_MASK
    } else {
        SCRATCHPAD_L2_MASK
    }
}

fn emit_program(program: &[CompiledInstruction]) -> Vec<u8> {
    let mut asm = Emitter(Vec::with_capacity(4096));
    // System V on both platforms: RDI=registers, RSI=scratchpad, EDX=rounding,
    // RCX=constants. The VM owns R8-R15 and XMM0-XMM11 inside this leaf function.
    asm.save_vm_gprs();
    asm.alu_imm(true, 5, RSP, 8);
    asm.mxcsr(3, 0); // stmxcsr
    asm.set_rounding();

    for i in 0..8 {
        asm.integer(MOV, i + 8, mem(RDI, i as i32 * 8));
    }
    for i in 0..12 {
        asm.packed(0x10, i, mem(RDI, F_OFFSET + i as i32 * 16)); // movupd
    }
    for i in 0..3 {
        asm.packed(0x10, XMM_SCALE + i, mem(RCX, i as i32 * 16));
    }

    emit_body(&mut asm, program);
    store_registers(&mut asm);
    restore_rounding(&mut asm);
    asm.alu_imm(true, 0, RSP, 8);
    asm.restore_vm_gprs();
    asm.byte(0xc3);
    asm.0
}

fn emit_full_loop(program: &[CompiledInstruction], config: &VmConfiguration) -> Vec<u8> {
    const MX: i32 = 8;
    const MA: i32 = 12;
    const SP0: i32 = 16;
    const SP1: i32 = 20;
    const COUNT: i32 = 24;
    const FRAME_BYTES: u32 = 32;
    const SP_MASK: u32 = ((SCRATCHPAD_L3_SIZE - 1) & !63) as u32;
    const DATASET_MASK: u32 = ((DATASET_BASE_SIZE - 1) & !63) as u32;
    const STORE: &[u8] = &[0x89];

    let mut asm = Emitter(Vec::with_capacity(4096));
    asm.save_vm_gprs();
    asm.byte(0x53); // push rbx
    asm.integer(MOV, RBX, Register(8)); // fifth System V argument
    asm.alu_imm(true, 5, RSP, FRAME_BYTES);
    asm.mxcsr(3, 0);
    asm.set_rounding();

    for (offset, value) in [
        (MX, config.mx),
        (MA, config.ma),
        (SP0, config.mx),
        (SP1, config.ma),
        (COUNT, RANDOMX_V1_ITERATIONS as u32),
    ] {
        asm.op(&[], false, &[0xc7], 0, mem(RSP, offset));
        asm.imm32(value);
    }
    for i in 0..8 {
        asm.integer(MOV, i + 8, mem(RDI, i32::from(i) * 8));
    }
    for i in 0..4 {
        asm.packed(0x10, i + 8, mem(RDI, A_OFFSET + i32::from(i) * 16));
    }
    for i in 0..3 {
        asm.packed(0x10, XMM_SCALE + i, mem(RCX, i32::from(i) * 16));
    }

    let loop_start = asm.0.len();
    let [r0, r1, r2, r3] = config.read_regs.map(|reg| 8 + reg as u8);

    // Scratchpad addresses and register loads at the start of the iteration.
    asm.integer(MOV, RAX, Register(r0));
    asm.integer(XOR, RAX, Register(r1));
    asm.integer(MOV, RDX, Register(RAX));
    asm.bytes(&[0x48, 0xc1, 0xea, 32]); // shr rdx, 32
    for (register, offset) in [(RAX, SP0), (RDX, SP1)] {
        asm.op(&[], false, XOR, register, mem(RSP, offset));
        asm.alu_imm(false, 4, register, SP_MASK);
        asm.op(&[], false, STORE, register, mem(RSP, offset));
    }
    for i in 0..8 {
        asm.integer(XOR, i + 8, indexed(RSI, RAX, 0, i32::from(i) * 8));
        asm.op(
            &[0xf3],
            false,
            &[0x0f, 0xe6],
            i,
            indexed(RSI, RDX, 0, i32::from(i) * 8),
        ); // cvtdq2pd
        if i >= 4 {
            asm.packed(0x54, i, Register(XMM_MANTISSA));
            asm.packed(0x56, i, Register(XMM_EXPONENT));
        }
    }

    emit_body(&mut asm, program);

    // Read the old MA, then exchange MA with the updated MX.
    asm.op(&[], false, MOV, RAX, mem(RSP, MA));
    asm.op(&[], false, MOV, RDX, Register(r2));
    asm.op(&[], false, XOR, RDX, Register(r3));
    asm.op(&[], false, XOR, RDX, mem(RSP, MX));
    asm.op(&[], false, STORE, RAX, mem(RSP, MX));
    asm.op(&[], false, STORE, RDX, mem(RSP, MA));
    asm.alu_imm(false, 4, RAX, DATASET_MASK);
    asm.alu_imm(false, 4, RDX, DATASET_MASK);
    let offset = config.dataset_offset as i32;
    asm.op(&[], false, &[0x0f, 0x18], 0, indexed(RBX, RDX, 0, offset)); // prefetchnta
    for i in 0..8 {
        asm.integer(XOR, i + 8, indexed(RBX, RAX, 0, offset + i32::from(i) * 8));
    }

    // Store integers to SP1 and F xor E to SP0, then clear both address seeds.
    asm.op(&[], false, MOV, RAX, mem(RSP, SP1));
    asm.op(&[], false, MOV, RDX, mem(RSP, SP0));
    for i in 0..8 {
        asm.integer(STORE, i + 8, indexed(RSI, RAX, 0, i32::from(i) * 8));
    }
    for i in 0..4 {
        asm.packed(0x57, i, Register(i + 4));
        asm.packed(0x11, i, indexed(RSI, RDX, 0, i32::from(i) * 16));
    }
    asm.op(&[], true, &[0xc7], 0, mem(RSP, SP0));
    asm.imm32(0);
    asm.op(&[], false, &[0x83], 5, mem(RSP, COUNT)); // sub dword ptr [rsp+COUNT], 1
    asm.byte(1);
    asm.jump_if(0x85, loop_start); // jnz

    store_registers(&mut asm);
    restore_rounding(&mut asm);
    asm.alu_imm(true, 0, RSP, FRAME_BYTES);
    asm.byte(0x5b); // pop rbx
    asm.restore_vm_gprs();
    asm.byte(0xc3);
    asm.0
}

fn emit_body(asm: &mut Emitter, program: &[CompiledInstruction]) {
    use VmOpcode::*;
    let mut offsets = Vec::with_capacity(program.len());
    for entry in program {
        offsets.push(asm.0.len());
        let instruction = entry.instruction;
        let dst = 8 + (instruction.dst & 7);
        let src = 8 + (instruction.src & 7);
        let fdst = instruction.dst & 3;
        let asrc = 8 + (instruction.src & 3);
        let imm = instruction.immediate;
        let modifier = instruction.modifier;
        match entry.decoded_opcode {
            IaddRs => {
                let displacement = if dst == 13 { imm as i32 } else { 0 };
                asm.integer(
                    &[0x8d],
                    dst,
                    indexed(dst, src, (modifier >> 2) & 3, displacement),
                );
            }
            IsubR | IxorR | ImulR => match (entry.decoded_opcode, dst == src) {
                (IsubR, true) => asm.alu_imm(true, 5, dst, imm),
                (IxorR, true) => asm.alu_imm(true, 6, dst, imm),
                (ImulR, true) => {
                    asm.integer(&[0x69], dst, Register(dst));
                    asm.imm32(imm);
                }
                (IsubR, false) => asm.integer(SUB, dst, Register(src)),
                (IxorR, false) => asm.integer(XOR, dst, Register(src)),
                (ImulR, false) => asm.integer(IMUL, dst, Register(src)),
                _ => unreachable!(),
            },
            ImulRcp => {
                if let Some(reciprocal) = entry.reciprocal {
                    asm.mov_imm64(RAX, reciprocal);
                    asm.integer(IMUL, dst, Register(RAX));
                }
            }
            IaddM | IsubM | ImulM | ImulhM | IsmulhM | IxorM => {
                // MUL uses RAX for the multiplicand.
                let index = if matches!(entry.decoded_opcode, ImulhM | IsmulhM) {
                    RCX
                } else {
                    RAX
                };
                let operand = if dst == src {
                    asm.scratch(index, None, imm, SCRATCHPAD_L3_MASK)
                } else {
                    asm.scratch(index, Some(src), imm, scratch_mask(modifier))
                };
                match entry.decoded_opcode {
                    IaddM => asm.integer(ADD, dst, operand),
                    IsubM => asm.integer(SUB, dst, operand),
                    ImulM => asm.integer(IMUL, dst, operand),
                    IxorM => asm.integer(XOR, dst, operand),
                    ImulhM | IsmulhM => asm.mul_high(dst, operand, entry.decoded_opcode == IsmulhM),
                    _ => unreachable!(),
                }
            }
            ImulhR | IsmulhR => asm.mul_high(dst, Register(src), entry.decoded_opcode == IsmulhR),
            InegR => asm.integer(&[0xf7], 3, Register(dst)),
            IrorR => asm.rotate(1, dst, src, imm),
            IrolR => asm.rotate(0, dst, src, imm),
            IswapR if dst != src => asm.integer(&[0x87], src, Register(dst)),
            IswapR | Nop => {}
            FswapR => {
                asm.packed(0xc6, dst - 8, Register(dst - 8)); // shufpd
                asm.byte(1);
            }
            FscalR => asm.packed(0x57, fdst, Register(XMM_SCALE)),
            FaddR => asm.packed(0x58, fdst, Register(asrc)),
            FsubR => asm.packed(0x5c, fdst, Register(asrc)),
            FmulR => asm.packed(0x59, fdst + 4, Register(asrc)),
            FsqrtR => asm.packed(0x51, fdst + 4, Register(fdst + 4)),
            FaddM | FsubM | FdivM => {
                let operand = asm.scratch(RAX, Some(src), imm, scratch_mask(modifier));
                asm.op(&[0xf3], false, &[0x0f, 0xe6], XMM_TEMP, operand); // cvtdq2pd
                match entry.decoded_opcode {
                    FaddM => asm.packed(0x58, fdst, Register(XMM_TEMP)),
                    FsubM => asm.packed(0x5c, fdst, Register(XMM_TEMP)),
                    FdivM => {
                        asm.packed(0x54, XMM_TEMP, Register(XMM_MANTISSA));
                        asm.packed(0x56, XMM_TEMP, Register(XMM_EXPONENT));
                        asm.packed(0x5e, fdst + 4, Register(XMM_TEMP));
                    }
                    _ => unreachable!(),
                }
            }
            Cbranch => {
                let branch = entry.branch.expect("compiled CBRANCH");
                asm.alu_imm(true, 0, dst, branch.immediate as u32);
                asm.op(&[], false, &[0xf7], 0, Register(dst)); // test r32, mask
                asm.imm32(branch.mask as u32);
                asm.jump_if(0x84, offsets[(branch.target + 1) as usize]); // jz
            }
            Cfround => {
                asm.integer(MOV, RDX, Register(src));
                asm.rotate(1, RDX, RDX, imm);
                asm.alu_imm(false, 4, RDX, 3);
                asm.set_rounding();
            }
            Istore => {
                let mask = if modifier >> 4 >= STORE_L3_CONDITION {
                    SCRATCHPAD_L3_MASK
                } else {
                    scratch_mask(modifier)
                };
                let address = asm.scratch(RAX, Some(dst), imm, mask);
                asm.integer(&[0x89], src, address);
            }
        }
    }
}

fn store_registers(asm: &mut Emitter) {
    for i in 0..8 {
        asm.integer(&[0x89], i + 8, mem(RDI, i as i32 * 8));
        asm.packed(0x11, i, mem(RDI, F_OFFSET + i as i32 * 16)); // movupd, store F/E
    }
}

fn restore_rounding(asm: &mut Emitter) {
    asm.mxcsr(3, 4);
    asm.mxcsr(2, 0);
    asm.op(&[], false, MOV, RAX, mem(RSP, 4));
    asm.bytes(&[0xc1, 0xe8, 13]); // shr eax, 13
    asm.alu_imm(false, 4, RAX, 3);
}

type DatasetFn = unsafe extern "sysv64" fn(*mut u64, *const Argon2Block, u64);

pub(crate) struct NativeDataset {
    execute: DatasetFn,
    _code: ExecutableCode,
}

impl NativeDataset {
    pub(crate) fn new(programs: &[PreparedSuperscalarProgram]) -> Result<Self, String> {
        use crate::superscalar::execute::Operation::{AddShift, MulReciprocal};
        if programs.iter().any(|program| {
            program.address_register >= 8
                || program.instructions.len() != program.reciprocals.len()
                || program.instructions.iter().zip(&program.reciprocals).any(
                    |(instruction, reciprocal)| {
                        instruction.dst >= 8
                            || instruction.src >= 8
                            || (matches!(instruction.operation, AddShift) && instruction.shift > 3)
                            || (matches!(instruction.operation, MulReciprocal)
                                && reciprocal.is_none())
                    },
                )
        }) {
            return Err("Programa Superscalar inválido".into());
        }
        let (code, entry) = ExecutableCode::new(&emit_dataset_item(programs))?;
        // The emitted function implements DatasetFn and the code owns its mapping.
        let execute = unsafe { std::mem::transmute::<*const u8, DatasetFn>(entry) };
        Ok(Self {
            execute,
            _code: code,
        })
    }

    pub(crate) fn item(&self, cache: &[Argon2Block], index: u64) -> [u64; 8] {
        assert_eq!(cache.len(), RANDOMX_CACHE_BLOCKS);
        let mut output = [0; 8];
        // The generated function addresses only cache lines selected by CACHE_LINE_MASK
        // and writes exactly eight words to the output.
        unsafe { (self.execute)(output.as_mut_ptr(), cache.as_ptr(), index) };
        output
    }
}

fn emit_dataset_item(programs: &[PreparedSuperscalarProgram]) -> Vec<u8> {
    use crate::superscalar::execute::Operation::*;

    const CACHE_LINE_MASK: u32 = (RANDOMX_CACHE_BLOCKS as u32 * 16) - 1;
    let mut asm = Emitter(Vec::with_capacity(16 * 1024));
    asm.save_vm_gprs();
    // System V: RDI=output, RSI=cache, RDX=item number.
    asm.integer(&[0x8d], 8, mem(RDX, 1));
    asm.mov_imm64(RAX, SUPERSCALAR_MUL0);
    asm.integer(IMUL, 8, Register(RAX));
    for (index, constant) in SUPERSCALAR_ADDS.into_iter().enumerate() {
        let dst = 9 + index as u8;
        asm.mov_imm64(dst, constant);
        asm.integer(XOR, dst, Register(8));
    }

    let mut address_register = RDX;
    for program in programs {
        asm.op(&[], false, MOV, RCX, Register(address_register));
        asm.alu_imm(false, 4, RCX, CACHE_LINE_MASK);
        asm.bytes(&[0xc1, 0xe1, 6]); // shl ecx, 6
        asm.op(&[], false, &[0x0f, 0x18], 1, indexed(RSI, RCX, 0, 0)); // prefetcht0

        for (instruction, reciprocal) in program.instructions.iter().zip(&program.reciprocals) {
            let dst = 8 + instruction.dst as u8;
            let src = 8 + instruction.src as u8;
            match instruction.operation {
                Sub => asm.integer(SUB, dst, Register(src)),
                Xor => asm.integer(XOR, dst, Register(src)),
                AddShift => {
                    let address = indexed(dst, src, instruction.shift as u8, 0);
                    asm.integer(&[0x8d], dst, address);
                }
                Mul => asm.integer(IMUL, dst, Register(src)),
                RotateRight => asm.rotate(1, dst, dst, instruction.immediate),
                AddImmediate => asm.alu_imm(true, 0, dst, instruction.immediate),
                XorImmediate => asm.alu_imm(true, 6, dst, instruction.immediate),
                MulHigh => asm.mul_high(dst, Register(src), false),
                SignedMulHigh => asm.mul_high(dst, Register(src), true),
                MulReciprocal => {
                    asm.mov_imm64(RAX, reciprocal.expect("prepared reciprocal"));
                    asm.integer(IMUL, dst, Register(RAX));
                }
            }
        }
        for i in 0..8 {
            asm.integer(XOR, i + 8, indexed(RSI, RCX, 0, i32::from(i) * 8));
        }
        address_register = 8 + program.address_register as u8;
    }

    for i in 0..8 {
        asm.integer(&[0x89], i + 8, mem(RDI, i32::from(i) * 8));
    }
    asm.restore_vm_gprs();
    asm.byte(0xc3);
    asm.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::randomx::program_chain::generate_program_v1;
    use crate::randomx::vm::initialize_vm;
    use crate::vm::compiler::compile_program;
    use crate::vm::instruction::VmInstruction;
    use crate::vm::interpreter::execute_compiled_program;
    use crate::vm::opcodes::decode_opcode;
    use crate::vm::program::{ProgramVersion, VmProgram};
    use crate::vm::registers::FpuRegister;

    fn mxcsr() -> u32 {
        let mut value = 0u32;
        // STMXCSR stores four bytes into the live local.
        unsafe {
            std::arch::asm!("stmxcsr [{ptr}]", ptr = in(reg) &mut value, options(nostack, preserves_flags));
        }
        value
    }

    fn compare(
        program: &VmProgram,
        registers: RegisterFile,
        scratch: &Scratchpad,
        mode: u32,
    ) -> usize {
        let compiled = compile_program(&program.instructions).unwrap();
        let masks = crate::vm::fpu::get_program_e_masks(&program.entropy);
        let full = FullProgram::new(&compiled, masks).unwrap();
        let mut interpreted = registers;
        let mut native = registers;
        let mut interpreted_scratch = Scratchpad::new();
        let mut native_scratch = Scratchpad::new();
        interpreted_scratch
            .as_bytes_mut()
            .copy_from_slice(scratch.as_bytes());
        native_scratch
            .as_bytes_mut()
            .copy_from_slice(scratch.as_bytes());

        let expected = execute_compiled_program(
            program,
            &compiled,
            &mut interpreted,
            &mut interpreted_scratch,
            768,
            mode,
        )
        .unwrap();
        let previous_mxcsr = mxcsr();
        let actual_mode = full.run(&mut native, &mut native_scratch, mode);
        assert_eq!(mxcsr(), previous_mxcsr);
        assert_eq!(actual_mode, expected.final_rounding_mode);
        assert_eq!(native.r, interpreted.r);
        for (actual, expected) in native.f.into_iter().chain(native.e).chain(native.a).zip(
            interpreted
                .f
                .into_iter()
                .chain(interpreted.e)
                .chain(interpreted.a),
        ) {
            assert_eq!(actual.bits(), expected.bits());
        }
        assert!(
            native_scratch.as_bytes() == interpreted_scratch.as_bytes(),
            "scratchpad differs"
        );
        expected.branches_taken
    }

    fn instruction(opcode: VmOpcode, dst: u8, src: u8, immediate: u32) -> VmInstruction {
        VmInstruction {
            opcode: (0..=255)
                .find(|&value| decode_opcode(value) == opcode)
                .unwrap(),
            dst,
            src,
            immediate,
            modifier: 0,
        }
    }

    #[test]
    fn full_program_takes_backward_branch_and_applies_all_rounding_modes() {
        let mut program = VmProgram {
            version: ProgramVersion::V1,
            entropy: [0; 16],
            instructions: vec![instruction(VmOpcode::IswapR, 0, 0, 0); 256],
        };
        // Adding -129 to 329 gives 200, 71 and then -58, so the jump is taken twice.
        program.instructions[0] = instruction(VmOpcode::Cbranch, 0, 0, 0xffff_ff7f);
        program.instructions[1] = instruction(VmOpcode::Cfround, 0, 1, 0);
        program.instructions[2] = instruction(VmOpcode::FaddR, 0, 0, 0);
        program.instructions[3] = instruction(VmOpcode::Istore, 2, 1, 0);
        let scratchpad = Scratchpad::new();
        for mode in 0..4 {
            let mut registers = RegisterFile::new();
            registers.r[0] = 329;
            registers.r[1] = u64::from(mode);
            registers.f[0] = FpuRegister::from_bits(1.0f64.to_bits(), 1.0f64.to_bits());
            registers.a[0] = FpuRegister::from_bits(0x3ca0000000000000, 0x3ca0000000000000);
            assert_eq!(compare(&program, registers, &scratchpad, (mode + 1) & 3), 2);
        }
    }

    #[test]
    fn full_program_matches_generated_programs_bit_for_bit() {
        let mut scratchpad = Scratchpad::new();
        let mut state = [0xa5; 64];
        crate::crypto::aes::fill_aes_1rx4(&mut state, scratchpad.as_bytes_mut()).unwrap();
        for index in 0..24u8 {
            let program = generate_program_v1(&[index; 64]).unwrap();
            let mut registers = RegisterFile::new();
            initialize_vm(&program.entropy, &mut registers);
            for i in 0..8 {
                registers.r[i] = program.entropy[i];
            }
            registers.f = registers.a;
            registers.e = registers.a;
            compare(&program, registers, &scratchpad, u32::from(index & 3));
        }
    }
}
