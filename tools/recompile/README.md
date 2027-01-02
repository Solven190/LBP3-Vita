# PPU and SPU recompilation

Static recompilation of Cell PPU and SPU code to C++20, written
from scratch from the public PowerPC and SPU instruction formats.
The reference decision for ps3recomp (MIT, study only, no code
copied) is in [docs/LAYOUT.md](../../docs/LAYOUT.md).

- `ppu_decode.py` — table-driven decoder for a documented core set:
  arithmetic, logic, compares, loads and stores, branches, LR/CTR
  moves, word multiply/divide (`mullw`, `mulhw`/`mulhwu`,
  `divw`/`divwu`; division by zero and `INT_MIN / -1` are
  architecturally undefined, so the model traps by name
  (`divw_undefined`/`divwu_undefined`) and writes nothing, and the
  overflow-enable forms stay unknown because XER is not modelled),
  sign extension (`extsb`/`extsh`/`extsw`) and `cntlzw`,
  `rlwinm` in all its rotate/mask forms (the record form
  sets CR0 from the 32-bit result), the 64-bit group the real
  entry code needs first (`ldu`/`stdu` update forms, base moving
  only after a successful access; `rldicl`/`rldicr`/`rldic`/
  `rldimi`/`rldcl`/`rldcr`; the carry/borrow family `addc`/
  `subfc`/`adde`/`subfe`/`addze`/`subfze`/`addme`/`subfme` and
  `addic`/`addic.`/`subfic` against the modelled XER CA bit),
  and a floating-point core:
  `lfs`/`lfd`/`stfs`/`stfd`, single and double add/subtract/
  multiply/divide, `fcmpu`/`fcmpo` (a NaN sets the unordered
  condition value), `frsp`, `fmr`/`fneg`/`fabs`, and the integer
  conversions `fctiw`/`fctiwz`/`fctid`/`fctidz`/`fcfid` with
  documented saturation, and a VMX core: quadword `lvx`/`lvxl`/
  `stvx`/`stvxl` (the effective address is aligned down to 16
  bytes, lane 0 at the lowest address, bounds checked for the
  whole quadword so a failed access changes nothing), single-
  precision `vaddfp`/`vsubfp`, `vmaddfp`/`vnmsubfp` (VMX has no
  plain float multiply; the multiply is fused and rounded once),
  and `vor`, which is also the register move (`vmr`). Vector
  registers hold lane bits, so load, store and move preserve NaN
  payloads exactly; an arithmetic NaN payload is host-defined.
  Evidence from the real executable then added, in the order
  discovery stopped on each family: integer VMX (splat immediate
  and register, fixed/float conversion with saturation setting
  the modelled VSCR SAT bit, max/min, `vsel`/`vperm`/`vsldoi`,
  logic, element and whole-vector shift/rotate, merge, pack,
  add/subtract modulo/saturating/carry, multiply even/odd, the
  VA multiply-add and multiply-sum forms, compares with the
  dotted form setting CR6, and float max/min, estimate and
  rounding unary forms; estimates are modelled exact, a
  documented divergence inside the estimate bound), Cell
  left/right partial quadword and element load/store with
  `lvsl`/`lvsr` shift controls, the indexed load/store family
  including floating-point forms and `stfiwx`, scalar
  `fsqrt`/`fsqrts`/`fres`/`frsqrte`, 64-bit multiply/divide
  (undefined divisions trap by name), doubleword register
  shifts with the documented seven-bit count, one-field CR
  moves `mfocrf`/`mtocrf`, `mcrf`, the VRSAVE SPR as plain
  storage, FPSCR moves against plain FPSCR storage (exception
  bits and rounding modes not modelled), and `fnabs`. The
  floating-point record form traps by name (`fpscr_record`)
  because CR1 comes from FPSCR, which is not modelled yet. An unknown
  encoding raises `UnknownInstruction` naming its address and word;
  nothing is guessed.
- `ppu_lift.py` — generates one readable C++ function per block,
  running against `lbp3::PpuState` and `GuestMemory`
  (`engine/guest/ppu_state.hpp`). A branch outside the block sets
  `pc` and returns for the caller to dispatch. An unknown
  instruction or an out-of-arena address becomes a named trap.
- `ppu_functions.py` — discovers function boundaries from evidence
  only: known entry points and direct call targets seed functions,
  and each extent is the instructions reachable from its seed.
  Function descriptors (OPD pairs) scanned in data seed soft
  functions: nothing proves them reachable, so one that cannot be
  discovered cleanly is refused by name in `refused_data_seeds`
  instead of failing discovery, while a function a proven
  function calls is proven and fails hard. A soft function's
  direct callee is seeded soft itself, recursively and only for
  direct call targets, under the same refusal rule;
  an explicit `soft_callee_limit` caps how many addresses are
  seeded that way (the cap is spent ranked by distinct
  soft-caller count, most first, address breaking ties, so
  the lowest-ranked are refused by name past the cap with
  their caller count), while the pipeline default seeds the
  whole closure in one cycle, and each
  address is seeded soft at most once, so the closure
  terminates on call cycles. Execution-profile seeds
  (`profile_seeds`, addresses a prior run demonstrably reached,
  supplied as input data and never hardcoded) are stronger
  evidence than soft ranking: seeded proven-reachable with no
  descriptor needed, overriding soft refusal or the limit, and
  hard-failing discovery if undiscoverable. A
  non-link branch to another seed is a tail call, recorded in
  `tail_calls` without merging the target into the caller; two
  functions branching to one target make that convergence point a
  shared-tail seed. A jump table is recognised only from its full
  documented pattern: `cmpli` bounds check, greater-than branch to
  the default, `addis`/`addi` constant table base, the index scaled
  by 4 (`mulli` by 4, or the `rlwinm` slwi form sh=2, mb=0, me=29
  with no record), `add`, `lwzx` table load, `mtctr`, `bcctr`, with
  every register in the chain distinct. Its entries are recorded in
  `jump_tables` and become labels; a table or entry outside the
  image or misaligned is a named error. A partial shape is not a
  table: the indirect branch stays ordinary and an undiscovered
  target traps by name. Discovery repeats until the seed set is stable,
  so boundaries never depend on processing order. Self-recursion,
  direct and conditional tail calls and shared tails are tested
  synthetically against a reference interpreter. Out-of-range or
  misaligned targets, unknown instructions, code falling off the
  image end are named errors; indirect
  targets are recorded, never guessed. Falling through into
  another seed is a tail call to it, a cold block may sit after
  other functions so extents overlap in range while reachable
  sets stay disjoint, and a branch into another function's
  middle shares its tail chunk. A single branch to unknown
  code still merges it into the caller, because no evidence
  separates an internal label from a tail call there.
- `ppu_dispatch.py` — generates the lifted chunks and a `pc`
  dispatcher. Every evidence address inside a function (seed,
  direct labels, call resume sites) dispatches, so returns and
  indirect branches to known entries work. Each chunk lifts
  only to the next chunk boundary or the end of its contiguous
  reachable run, then sets `pc` there, so shared tails exist
  once and code is never duplicated per function. An address with no
  chunk traps by name (`unknown_pc`), as does the step limit.
  With PRX import stubs given, the dispatcher also takes the
  runtime kernel and pc arriving at a bound import entry calls
  the named stub, which resumes at lr; discovery treats import
  entries as external, never decoding or merging them, and an
  import entry overlapping discovered code is a named error.
- `service_stubs.py` — generates C++ stubs from PRX import tables
  (`tools/elf/prx.py`). Each distinct library/NID pair gets one stub
  keyed `library:0xNNNNNNNN`, bound to every distinct guest entry
  that imports it; duplicate imports are recorded, not redefined.
  A stub asks the runtime kernel for that exact key, so a registered
  implementation passes through and a missing service is refused by
  library, NID and reason, returns -1 in r3, and resumes at lr. No
  service name is invented from a NID. Variable and TLS imports are
  recorded as unsupported, never faked as callable services, and a
  malformed table yields named errors and no source. The manifest
  types live in `engine/services/service_stubs.hpp`.
- `pipeline.py` — the end-to-end path from ELF bytes to lifted
  C++: load segments and apply relocations (`tools/elf`), turn
  PRX import tables into named stubs with entries rebased to the
  load base, discover functions from the entry point, then lift
  with the dispatcher.
  Each stage feeds the next and a failure stops the pipeline at
  its stage, named by stage and reason, with no generated source.
  The result carries the loaded image beside the source, so a
  caller maps the image into guest memory at the load base and
  runs the dispatcher against it. The command line form writes
  the generated source only on success, and accepts
  `--profile-seeds FILE` (one reached address per line) as
  execution-profile input data.

- `spu_decode.py` / `spu_lift.py` — an SPU core: immediate loads
  (`il`, `ila`, `ilh` into every halfword, `ilhu`/`iohl`
  forming a 32-bit constant from unsigned halves), word add/subtract immediate and register forms
  (`ai`, `sfi`, `a`, `sf`), the carry/borrow family (`addx`,
  `sfx`, `cgx`, `bgx` reading the least-significant bit of the
  rt input as carry/borrow-in, the remaining rt input bits
  reserved; `cg` and `bg` writing only the carry/borrow-out
  0 or 1), word logic register and immediate
  forms (`and`, `xor`, `nand`, `nor`, `or`, `andc`, `orc`,
  `eqv`, `andi`, `xori`,
  `ori`), bit select (`selb`), byte shuffle (`shufb`; each
  control byte selects a byte of either source or the constants
  0, 0x80, 0xFF by its documented pattern), word shift/rotate
  register and immediate forms (`shl`, `rot`, `shli`, `roti`;
  shift counts are the low six bits and 32 or more gives zero,
  rotate counts the low five bits), word masked rotate
  (`rotm`/`rotma` and immediate `rotmi`/`rotmai`; right shift by
  the two's complement of the low six count bits, logically or
  with sign copies, 32 or more shifting the whole word away),
  word compares (`ceq`, `cgt` signed, `ceqi`,
  `cgti`), single-precision
  `fa`/`fs`/`fm` and fused `fma`/`fms`/`fnms` (RRR fields
  rotated as with `mpya`; the multiplication is exact and
  rounded once), float compares `fceq`/`fcgt` and magnitude
  `fcmeq`/`fcmgt` (all-ones or zero per lane; two zeros equal
  and never greater, NaN false), and float/integer converts
  `csflt`/`cuflt` (integer to float divided by 2**scale) and
  `cflts`/`cfltu` (multiplied by 2**scale, truncated, saturated
  to the signed/unsigned range; scale from the I8 field, valid
  0..127, outside that a named `scale_undefined` trap writing
  nothing), single-precision estimates `frest`/`frsqest` and
  interpolation `fi` (documented sign/exponent/13-bit base/
  10-bit step format; the estimate packs a zero step and rounds
  the base, so the relative error against the true reciprocal
  or reciprocal square root is at most 2**-14 in the normal
  range, exact Cell table results not claimed; zero-exponent
  inputs give the maximum sfp magnitude and results below
  2**-126 flush to signed zero; `fi` evaluates the documented
  equation exactly, rounding to nearest even), quadword
  local-store `lqd`/`stqd`, `lqx`/`stqx` (preferred slots of
  ra and rb added), `lqa`/`stqa` (sign-extended I16 with two
  zero bits appended as the address) and `lqr`/`stqr` (that
  value added to the instruction address); every effective
  address is aligned down to 16 bytes and bounds checked for
  the whole quadword so a failed access changes nothing, where
  hardware would mask with LSLR instead. Generate-controls
  forms (`cbd`/`cbx`, `chd`/`chx`, `cwd`/`cwx`, `cdd`/`cdx`)
  build the `shufb` insertion mask over the base controls
  0x10..0x1F at the aligned low four address bits: the d-forms
  add the signed I7 offset to the preferred slot of ra, the
  x-forms add the preferred slots of ra and rb. Branches
  (`br`/`bra`/`brsl`/`brasl`, conditional `brz`/`brnz` testing
  word element 0 and `brhz`/`brhnz` testing halfword element 1,
  `bi`/`bisl`, `lnop`; indirect conditional forms and `iret`
  stay named unknowns). Registers are
  128-bit lane bits in `engine/spu/spu_state.hpp`, beside a bounded
  local store whose size the caller chooses (256 KB on hardware).
  An indirect branch to an address inside the lifted block resumes
  there, so call and return work within one chunk; anything else
  sets `pc` and returns. Channel instructions (`rdch`, `wrch`,
  `rchcnt`) lift against the MFC model in
  `engine/spu/spu_dma.hpp` when the caller binds one; with none
  bound they trap by name (`channel_unavailable`). The multiply
  family works on the 16-bit halves of each word lane: low-half
  `mpy`/`mpyu`, immediate `mpyi`/`mpyui` (the immediate
  sign-extends to 16 bits first), multiply-and-add `mpya` (its
  RRR fields sit rotated against `selb`/`shufb`: rt on top, rc
  at the bottom), high-half `mpyh` (product shifted left 16),
  `mpys` (sign-extended high half of the product), and
  `mpyhh`/`mpyhha`/`mpyhhu`/`mpyhhau`, the accumulate forms
  adding into rt itself. Halfword add/subtract/compare forms
  (`ah`, `sfh`, `ahi`, `sfhi`, `ceqh`, `cgth` signed, `ceqhi`,
  `cgthi`) work on the two independent 16-bit halves of each
  lane, wrapping modulo 2^16 with no carry between halves and
  all-ones or zero compare results per half. Byte compares
  (`ceqb`, `cgtb` signed, `clgtb` unsigned, and immediate
  `ceqbi`/`cgtbi`/`clgtbi` against the low eight bits of the
  signed 10-bit immediate) work on the four independent bytes
  of each lane; there is no byte add/subtract in the SPU
  instruction set. Byte arithmetic (`avgb` averaging each byte
  pair as `(ra + rb + 1) >> 1`, `absdb` the unsigned absolute
  byte difference, `sumb` summing the four bytes of each word
  into halfwords, rb sum left and ra sum right) completes the
  byte group. The logical compares (`clgt`, `clgti`,
  `clgth`, `clgthi`) treat word and halfword elements as
  unsigned, immediates sign-extended first. Byte logic
  immediates (`andbi`/`orbi`/`xorbi`, low eight bits in every
  byte) and halfword logic immediates (`orhi`/`andhi`/`xorhi`,
  immediate sign-extended to 16 bits into each halfword)
  complete the immediate logic group. Halfword shift/rotate
  forms (`shlh`/`shlhi`, `roth`/`rothi`, `rotmah`/`rotmahi`,
  `rotmh`/`rotmhi`) take an independent count per halfword:
  shift counts are the low five bits and 16 or more gives zero,
  rotate counts the low four bits, and the masked forms shift
  right by the two's complement of the low five count bits,
  sign fill (arithmetic) or zero (logical) at 16 or more.
  Quadword rotate-by-bytes forms (`rotqby`/`rotqbyi` rotating
  left by the low four count bits, `rotqmby`/`rotqmbyi` shifting
  right by the two's complement of the low five count bits, and
  `shlqby`/`shlqbyi` shifting left by the low five, sixteen or
  more giving zero for both shifts) move the whole sixteen
  bytes, byte 0 the most significant byte of word element 0,
  register counts read from that element only. Quadword
  rotate-by-bits forms (`rotqbi`/`rotqbii` rotating left and
  `shlqbi`/`shlqbii` shifting left by the low three count bits,
  `rotqmbi`/`rotqmbii` shifting right by the two's complement
  of the low three count bits) move the whole 128 bits the
  same way, immediates the documented u3/s3 values.
  Double-precision arithmetic (`dfa`/`dfs`/`dfm` on the two
  doubleword slots, word elements 0-1 and 2-3 with the even
  element the high word, and the fused `dfma`/`dfms`/`dfnms`/
  `dfnma` reading rt also as the addend with the multiplication
  exact and rounded once, the negate forms negating the rounded
  result except that a QNaN result has sign bit zero) is host
  double; FPSCR exception flags are not modelled. Double
  compares (`dfceq`/`dfcgt` and magnitude `dfcmeq`/`dfcmgt`,
  all-ones or zero per doubleword; two zeros equal and never
  greater, NaN false) and converts (`frds` rounding each double
  to single in the left word slot with the right zeroed, `fesd`
  extending the left-slot single to double and ignoring the
  right) are host double/float with round-to-nearest-even, the
  FPSCR default; FPSCR rounding modes are not modelled and
  denormal inputs are not forced to zero.
  Count and sign-extend forms (`clz` per word, zero giving 32;
  `cntb` ones per byte; `xsbh` low byte of each halfword to
  16 bits, `xshw` low halfword of each word to 32 bits, `xswd`
  low word of each doubleword to 64 bits with the sign filling
  the left word) take a single source register. Select-mask
  generation (`fsmbi` expanding each immediate bit to a byte,
  `fsmb`/`fsmh`/`fsm` expanding the rightmost 16/8/4 bits of
  the preferred slot to bytes, halfwords or words, left to
  right) feeds `selb`. Gather bits (`gb`/`gbh`/`gbb`
  collecting the rightmost bit of each word, halfword or byte
  into the preferred slot, element 0 most significant, every
  other bit zero) is its inverse.
  SPU single precision is not IEEE 754 (extended exponent range,
  flush behaviour); lifted float arithmetic is host float for now
  and exact Cell results are not claimed.

- `spu_image.py` — extracts embedded SPU images from a PPU
  executable. The documented shape only: an ELF32 big-endian
  ET_EXEC/ET_DYN image with e_machine EM_SPU (23) inside a
  PT_LOAD segment or SHT_PROGBITS section. Each candidate is
  validated whole (ranges inside its containing range, segment
  memory inside the 256 KB local store or a caller-chosen
  bound, no overlapping load segments, entry inside an
  executable segment); a truncated, oversized or unsupported
  candidate is a named error and no image is returned at all.
  The same image found in a segment and a section is reported
  once with both sources. `local_store_image` loads the image
  into a bounded local store with a zero memsz tail, and
  `lift_image` lifts its executable segment from the entry
  point through `spu_lift.py`. Raw SPURS job modules are not
  ELFs and are not recognised here.
- `spu_dispatch.py` — discovers SPU chunks across every
  executable segment of an image from evidence only: the entry
  point and direct call targets seed functions, direct branch
  targets are labels, and call resume sites dispatch, so a call
  into another segment and its indirect return both route
  through the generated `pc` dispatcher. The dispatcher runs
  until the caller's exit address, a trap, or the step limit;
  an address with no chunk traps by name (`unknown_pc`). A
  direct target outside every executable segment, an unknown
  reachable instruction, code falling off a segment end and
  overlapping segments are named errors; unreachable words are
  data and are never decoded. `lift_image_dispatch` lifts an
  extracted image whole, where `lift_image` lifts one segment.
  The dispatcher passes the caller's MFC model to every chunk,
  so channel and DMA work crosses segments like calls do.
- SPU channels and DMA (`engine/spu/spu_dma.hpp`) — the MFC
  command-parameter channels (local-store address, effective
  address high/low, size, tag, command) issue GET/PUT transfers
  between the bounded local store and the bounded guest arena,
  and tag-group completion is waited on through the tag mask,
  tag update and tag status channels. Documented sizes only:
  1/2/4/8 bytes naturally aligned with matching low address
  bits, or a multiple of 16 up to 16 KB with both addresses
  16-byte aligned. Every request is validated whole before a
  byte moves, so an out-of-bounds, misaligned or unsupported
  request is refused by name with no partial write. Transfers
  complete synchronously, so fence/barrier variants share the
  plain command. List commands (GETL/PUTL) read 8-byte
  big-endian elements (transfer size and effective-address low
  half) from the local store, land each segment 16-byte aligned
  from the data buffer start, and validate the whole list
  before a byte moves, so a bad element anywhere refuses by
  name with its index and transfers nothing. Mailboxes carry
  32-bit messages to and from the host (outbound and interrupt
  one entry each, inbound a four-entry queue) and the two signal
  notification registers take host writes in overwrite or
  logical-OR mode, cleared by the program's read; reading an
  empty mailbox or signal or writing a full mailbox refuses by
  name instead of stalling or dropping a message. Atomic
  commands (GETLLAR/PUTLLC/PUTLLUC) reserve and write back one
  128-byte cache line, 128-byte aligned on both sides; a
  conditional write whose reserved line changed reports failure
  on the RdAtomicStat channel and writes nothing, and a DMA
  write overlapping the reserved line breaks the reservation.
  Events synchronise the program on several sources at once
  through RdEventStat/WrEventMask/WrEventAck/RdEventMask, for
  the bits whose sources are modelled (tag status, inbound
  mailbox written, PU mailbox and interrupt-mailbox available,
  signal 1/2, lock-line reservation lost): modelled sources
  raise their bit, status reports pending bits with the mask
  applied and clears nothing, only an acknowledge clears the
  bits it names, and a masked event stays pending unreported
  until unmasked. Masking, acknowledging or raising an
  unsupported bit, or reading status with nothing masked
  pending, refuses by name with state unchanged.
  Stall-and-notify list elements and asynchronous timing are
  not modelled and refuse by name.

Not yet: the rest of VMX and SPU, SPRs beyond LR/CTR, XER and
overflow forms, FPSCR and VSCR exception bits and rounding-mode
control, load/store update and string forms, and SPURS. Each
arrives with its own tests, driven by what real code actually
uses.
