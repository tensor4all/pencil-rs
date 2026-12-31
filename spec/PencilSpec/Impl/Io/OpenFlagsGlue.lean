import PencilSpec.Algorithm.Io.NamedCollections

/-!
# The exclusive-create flag choice (#445, PR 8e1; glue kind `flag-selection`)

Rust picks the native open flags in three local dispatches: the `FileOpenMode` match of
`ffi.rs::file_open` (MPI-IO), and the `write`/`update` dispatch of `ffi.rs::hdf5::file_open`
(parallel HDF5) and `serial_hdf5.rs::open_file` (serial HDF5). Each is transcribed here, and its
`final` states that the flags it picks are `NamedCollections.mpiFlags` and
`NamedCollections.hdf5CreateFlags`. What the native constants and calls do with those flags
(`openFlags` below, and `NamedCollections.nativeOpen`) is `trusted:mpi-native` /
`trusted:hdf5-native`.
-/

namespace PencilSpec.Impl.Io.OpenFlagsGlue

open PencilSpec.Algorithm.Io.NamedCollections

/-! ## MPI-IO -/

/-- The `MPI_MODE_*` bits that `ffi.rs::file_open` passes to `MPI_File_open`. -/
structure MpiModeBits where
  wronly : Bool := false
  rdwr : Bool := false
  rdonly : Bool := false
  create : Bool := false
  excl : Bool := false

/-- Transcription of the `match mode` of `ffi.rs::file_open`, with `FileMode` naming
`mpi_io::FileOpenMode` constructor for constructor: `Write` is `WRONLY | CREATE | EXCL`, `Update`
is `RDWR`, `Create` is `RDWR | CREATE | EXCL` and `Read` is `RDONLY`. -/
def mpiFileOpenFlags : FileMode → MpiModeBits
  | .write => { wronly := true, create := true, excl := true }
  | .update => { rdwr := true }
  | .create => { rdwr := true, create := true, excl := true }
  | .read => { rdonly := true }

/-- The native meaning of the bits (`trusted:mpi-native`, MPI 4.1 §14.2.1): `MPI_MODE_CREATE`
creates a missing file, `MPI_MODE_EXCL` makes an existing file an error, and no mode truncates. -/
def MpiModeBits.openFlags (bits : MpiModeBits) : OpenFlags := ⟨bits.create, bits.excl, false⟩

/-- **`NamedCollections.mpiFlags`**: the bits that `ffi.rs::file_open`, reached from
`open_file_collective` with `mode`, passes are `mpiFlags mode`. -/
theorem mpiFileOpenFlags_mpiFlags_final (mode : FileMode) :
    (mpiFileOpenFlags mode).openFlags = mpiFlags mode := by
  cases mode <;> rfl

/-! ## HDF5 -/

/-- The native HDF5 call and its access flag. -/
inductive Hdf5Open where
  | fopenRdwr
  | fcreateExcl
  | fopenRdonly

/-- Transcription of `ffi.rs::hdf5::file_open`: `update` opens with `H5F_ACC_RDWR`, else `write`
creates with `H5F_ACC_EXCL`, else opens with `H5F_ACC_RDONLY`. -/
def hdf5FileOpen (write update : Bool) : Hdf5Open :=
  if update then .fopenRdwr else if write then .fcreateExcl else .fopenRdonly

/-- Transcription of the native call of `serial_hdf5.rs::open_file`: `write` creates with
`H5F_ACC_EXCL`, else opens with `H5F_ACC_RDONLY`. -/
def serialOpenFile (write : Bool) : Hdf5Open :=
  if write then .fcreateExcl else .fopenRdonly

/-- The native meaning of the calls (`trusted:hdf5-native`): `H5Fcreate` with `H5F_ACC_EXCL`
creates a missing file and fails on an existing one; `H5Fopen` never creates or truncates. -/
def Hdf5Open.openFlags : Hdf5Open → OpenFlags
  | .fcreateExcl => ⟨true, true, false⟩
  | .fopenRdwr | .fopenRdonly => ⟨false, false, false⟩

/-- **`NamedCollections.hdf5CreateFlags`** (parallel HDF5): `ffi.rs::hdf5::file_open`, reached
from `open_hdf5_mode` with `write` and `update`, creates with `hdf5CreateFlags` and opens an
existing file otherwise. -/
theorem hdf5FileOpen_hdf5CreateFlags_final (write update : Bool) :
    (hdf5FileOpen write update).openFlags =
      if update then mpiFlags .update else if write then hdf5CreateFlags else mpiFlags .read := by
  cases write <;> cases update <;> rfl

/-- **`NamedCollections.hdf5CreateFlags`** (serial HDF5): `serial_hdf5.rs::open_file`, reached from
`write_hdf5_serial` with `write = true`, creates with `hdf5CreateFlags`; a read opens. -/
theorem serialOpenFile_hdf5CreateFlags_final (write : Bool) :
    (serialOpenFile write).openFlags = if write then hdf5CreateFlags else mpiFlags .read := by
  cases write <;> rfl

end PencilSpec.Impl.Io.OpenFlagsGlue
