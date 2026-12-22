# Opcode Emulator

A Python emulator for a small stack-based machine with a classical CPU, a QPU, and a hardware gate unit. Programs can run as readable instruction tuples or as 64-bit binary instruction words that the machine decodes as it fetches them.

The project revolves around a few key opcode design concepts:
  - When an operation needs more parameters than fit in the instruction, they are pushed onto the stack instead of stored in the operand field
  - Ints and floats have separate opcodes, so the stack can hold both and every operation knows exactly which type it expects
  - There is no call stack: the program counter is pushed onto the operand stack as the return address and popped by `ret` when the function completes

## Running it

```bash
python emulator.py
```

This runs the test programs and prints a disassembly of one of them. It needs Python 3.8+ and has no dependencies.

## Design

### Components

| Component | Responsibility |
|---|---|
| **CPU** | Owns the operand stack. Runs int and float arithmetic, stack manipulation, and branching. |
| **QPU** | Owns the qubits. Handles allocation, loss, and measurement. |
| **Hardware** | Gate unit. Applies `x`, `xor`, `qswap`, and `reset` to the QPU's qubits. |
| **Machine** | Fetches and decodes each instruction, routes it to the right component, and applies the effects it returns (jumps, prints, halts, pushes). |

### Large parameters go on the stack

Every instruction has a fixed 64-bit format with a single 32-bit operand field. Instead of making instructions wider when an operation needs more data, parameters are pushed onto the operand stack first, and the operation pops them.

`poly4` shows this. It evaluates a 4th degree polynomial, which takes five float coefficients plus an input value: 192 bits of parameters. These could never fit in the operand field, so `poly4` encodes as a bare opcode and reads everything from the stack. The coefficients are pushed from highest degree to lowest, so the last one is the constant term:

```python
("fpush", 2.0),  # x
("fpush", 1.0),  # c4
("fpush", 2.0),  # c3
("fpush", 3.0),  # c2
("fpush", 4.0),  # c1
("fpush", 5.0),  # c0 (constant)
("poly4",),      # 1*16 + 2*8 + 3*4 + 4*2 + 5 = 57.0
```

### No call stack

There is no hardware call stack. `call` pushes the return address onto the operand stack and jumps, and `ret` pops it back off. A function receives its argument with the return address on top:

```
[arg, ret]  -> function body ->  [result, ret]  -> ret
```

Functions use `swap` to move the return address out of the way and back. Because return addresses live on the operand stack, recursion works. The tests include a recursive sum.

### Separate int and float operations

Ints and floats have their own opcodes (`iadd` vs `fadd`, and so on), and each op checks that its operands have the right type. Mixing them is an error, and conversions are explicit with `itof` and `ftoi`. Integer results wrap around to 32 bits, as they would on real hardware.

## Instruction format

Each instruction is a 64-bit word:

| Bits | Field |
|---|---|
| 63–56 | Opcode (8 bits) |
| 55–32 | Reserved, must be 0 |
| 31–0 | Operand (32 bits) |

The opcode decides how the operand is read: a signed int32, the raw bits of a float32, or two 16-bit qubit indices. The reserved bits leave room for future fields. Because they must be 0, the decoder can also reject corrupted instructions. Furthermore, 64 bits is a natural word size which allows efficient reads.

For example, `("ipush", 21)` encodes to `0x0100000000000015`.

## Instruction set

Binary ops pop `b`, then `a`, and push `a op b`.

| Group | Instructions |
|---|---|
| Stack | `ipush n`, `fpush x`, `dup`, `swap`, `drop` |
| Integer | `iadd`, `isub`, `imul` |
| Float | `fadd`, `fsub`, `fmul`, `fdiv`, `poly4` |
| Conversion | `itof`, `ftoi` |
| Control flow | `jz target`, `jmp target`, `call target`, `ret`, `halt` |
| Output | `print` |
| QPU | `qalloc n`, `lose q`, `measure q` |
| Hardware | `x q`, `xor c t`, `qswap a b`, `reset q` |

### Opcodes

Each instruction's top byte is its opcode. The operand column shows what the low 32 bits hold.

| Opcode | Instruction | Operand |
|---|---|---|
| `0x00` | `halt` | none |
| `0x01` | `ipush` | int32 |
| `0x02` | `fpush` | float32 |
| `0x03` | `dup` | none |
| `0x04` | `swap` | none |
| `0x05` | `drop` | none |
| `0x10` | `iadd` | none |
| `0x11` | `isub` | none |
| `0x12` | `imul` | none |
| `0x20` | `fadd` | none |
| `0x21` | `fsub` | none |
| `0x22` | `fmul` | none |
| `0x23` | `fdiv` | none |
| `0x24` | `poly4` | none |
| `0x30` | `itof` | none |
| `0x31` | `ftoi` | none |
| `0x40` | `jz` | int32 (target) |
| `0x41` | `jmp` | int32 (target) |
| `0x42` | `call` | int32 (target) |
| `0x43` | `ret` | none |
| `0x44` | `print` | none |
| `0x60` | `qalloc` | int32 (count) |
| `0x61` | `lose` | int32 (qubit) |
| `0x62` | `measure` | int32 (qubit) |
| `0x70` | `x` | int32 (qubit) |
| `0x71` | `xor` | two 16-bit qubit indices |
| `0x72` | `qswap` | two 16-bit qubit indices |
| `0x73` | `reset` | int32 (qubit) |

## Example

```python
from emulator import Machine, encode_program

# Double a number with a function call
prog = [
    ("ipush", 21),
    ("call", 4),
    ("print",),      # 42
    ("halt",),
    ("swap",),       # 4: double   [ret, n]
    ("dup",),        #             [ret, n, n]
    ("iadd",),       #             [ret, 2n]
    ("swap",),       #             [2n, ret]
    ("ret",),
]

Machine().execute(prog)                   # [42]
Machine().execute(encode_program(prog))   # [42], run as binary
```

### The same program as bytecode

For example, `0x0100000000000015` breaks down as opcode `0x01` (`ipush`), reserved bits `0x000000`, and operand `0x00000015` (21). The Machine can run raw words directly:

```python
words = [
    0x0100000000000015,  # ipush 21
    0x4200000000000004,  # call 4
    0x4400000000000000,  # print
    0x0000000000000000,  # halt
    0x0400000000000000,  # swap
    0x0300000000000000,  # dup
    0x1000000000000000,  # iadd
    0x0400000000000000,  # swap
    0x4300000000000000,  # ret
]

Machine().execute(words)   # [42]
```
Built with the help of AI tools for testing and documentation.
