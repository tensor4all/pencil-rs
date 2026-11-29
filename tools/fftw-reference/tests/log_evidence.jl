# Evidence-extraction contract for the check.sh rejection helpers.
#
# The checker decides from a captured cargo/mpiexec log whether a test really
# rejected the intended fixture.  A native MPI run can end with an Open MPI
# session-cleanup warning followed by a NUL byte, and GNU grep then treats the
# whole log as binary: a non-quiet `grep` prints "binary file matches" instead
# of the evidence line, so a genuine rejection is refused.  These tests extract
# the trusted production shell functions from check.sh (definitions only, so a
# private byte-validator helper added later is loaded with the same closure) and
# run them in an independent Bash process over finite synthetic logs written
# into an owned temporary directory.  Log paths and text travel as quoted ARGV
# data, never as shell code, and no captured log is eval'd.  The old numerical
# suites are not executed or modified here.
using Test

const CHECK_SH = normpath(joinpath(@__DIR__, "..", "check.sh"))
const DIRECTION_CALL = "check_direction_rejection \"\$1\" \"\$2\" \"\$3\" \"\$4\""
const CORRUPTION_CALL = "reference_status=\"\$1\"\ncheck_corruption_log \"\$2\" \"\$3\""
const RANK_CALL = "require_rank_markers \"\$1\" \"\$2\" \"\$3\" \"\$4\""

# The real native failure ended with an unrelated Open MPI session-cleanup
# warning LF and then a NUL-only tail after the last LF.
const UNRELATED_NUL_TAIL = "Open MPI session cleanup: unrelated warning text\n\0"

# Definition-only extraction: every top-level `name() {` ... `}` block from the
# real checker.  Loading all definitions (and no executable top-level line)
# gives the target functions their full dependency closure, so a small private
# helper added later is picked up without changing this loader.
function check_function_definitions(source)
    lines = readlines(source)
    definitions = String[]
    index = firstindex(lines)
    while index <= lastindex(lines)
        if occursin(r"^[A-Za-z_][-A-Za-z0-9_]*\(\)[ ]*\{$", lines[index])
            closing = findnext(line -> occursin(r"^\}[ ]*$", line), lines, index + 1)
            closing === nothing && error("unterminated shell function at line $index")
            push!(definitions, join(lines[index:closing], "\n"))
            index = closing + 1
        else
            index += 1
        end
    end
    return join(definitions, "\n")
end

function run_evidence_check(definitions, invocation, arguments...)
    # Run under the production checker's shell options: the same errexit,
    # nounset and pipefail conditions decide accept or reject.  A legitimate
    # non-zero verdict is still observable as an unsuccessful Bash exit.
    script = "set -euo pipefail\n" * definitions * "\n" * invocation * "\n"
    stdout = IOBuffer()
    stderr = IOBuffer()
    command = Cmd(vcat(
        ["/bin/bash", "-c", script, "log-evidence-contract"],
        String[string(argument) for argument in arguments],
    ))
    ok = success(pipeline(command; stdout = stdout, stderr = stderr))
    return ok, String(take!(stdout)), String(take!(stderr))
end

function write_evidence_log(directory, name, body, tail = "")
    path = joinpath(directory, name * ".log")
    open(path, "w") do io
        write(io, body)
        write(io, tail)
    end
    return path
end

# Re-run an already written negative fixture with the real MPI failure shape
# appended: an unrelated warning LF and then a NUL-only tail.
function write_evidence_log_with_tail(directory, name, source, tail)
    return write_evidence_log(directory, name, String(read(source)), tail)
end

# Mirrors the real direction-rejection log: the parser test emits the STARTED
# marker, the fixture case, the Rust panic value, and the cargo summary.
function direction_log(cases, reason; include_start = true, include_result = true,
                       failed_name = "fftw_direction_reference_parser")
    lines = ["running 1 test"]
    if include_start
        push!(lines, "test fftw_direction_reference_parser ... PENCIL_FFTW_DIRECTION_REFERENCE_STARTED")
        for case_name in cases
            push!(lines, "PENCIL_FFTW_DIRECTION_REFERENCE_STARTED case=" * case_name)
        end
    end
    append!(lines, [
        "thread 'fftw_direction_reference_parser' panicked at tests/fftw_reference.rs:3866:77:",
        "called `Result::unwrap()` on an `Err` value: \"" * reason *
            ": actual=3.69599990844726562e1 expected=1.36959999999999980e2 error=1.000e2 bound=4.139e-3\"",
        "FAILED",
        "",
        "failures:",
        "",
        "failures:",
        "    " * failed_name,
    ])
    include_result && push!(lines,
        "test result: FAILED. 0 passed; 1 failed; 0 ignored; 0 measured; 5 filtered out; finished in 0.37s")
    return join(lines, "\n") * "\n"
end

# Mirrors the real base-matrix corruption log: one comparison of actual,
# expected and bound under a named comparison context.
function corruption_log(; include_start = true, actual = true, expected = true,
                        bound = true, include_result = true,
                        failed_name = "fftw_reference_matrix",
                        context = "mixed C2C forward")
    lines = String[]
    include_start && push!(lines, "PENCIL_FFTW_REFERENCE_MATRIX_STARTED")
    fields = String[]
    actual && push!(fields, "actual=1")
    expected && push!(fields, "expected=2")
    bound && push!(fields, "bound=0.5")
    push!(lines, context * ": " * join(fields, " "))
    push!(lines, "    " * failed_name)
    include_result && push!(lines,
        "test result: FAILED. 0 passed; 1 failed; 0 ignored; 0 measured; 5 filtered out; finished in 0.1s")
    return join(lines, "\n") * "\n"
end

function rank_log(marker, ranks, fields)
    return join(["$marker rank=$rank $fields" for rank in ranks], "\n") * "\n"
end

@testset "check.sh log evidence" begin
    @test isfile(CHECK_SH)
    definitions = check_function_definitions(CHECK_SH)
    for name in ("check_direction_rejection", "check_corruption_log", "require_rank_markers")
        @test occursin(name * "()", definitions)
    end

    mktempdir() do directory
        @testset "direction rejection evidence" begin
            reason = "direction backward real"
            clean_body = direction_log(["mixed_r2c_even"], reason)
            clean_log = write_evidence_log(directory, "direction-clean", clean_body)

            @testset "accepts status $status rejection" for status in ("101", "1")
                ok, _, err = run_evidence_check(definitions, DIRECTION_CALL, status,
                                                clean_log, "mixed_r2c_even", reason)
                ok || println(err)
                @test ok
            end

            # The incident: the real log ended with an unrelated Open MPI
            # session-cleanup warning line and a NUL-only tail, so the old
            # `grep ... | tail -n1` saw a binary file and refused a genuine
            # rejection.  A NUL-only tail after the last LF is harmless.
            trailing_nul = "Open MPI session cleanup: unrelated warning text\n\0"
            nul_log = write_evidence_log(
                directory, "direction-trailing-nul", clean_body, trailing_nul)
            ok, _, err = run_evidence_check(
                definitions, DIRECTION_CALL, "101", nul_log, "mixed_r2c_even", reason)
            ok || println("CM_REFERENCE_NUL_LOG_EVIDENCE: a valid direction rejection ",
                          "with an unrelated warning line and a trailing NUL-only ",
                          "tail was refused: ", err)
            @test ok

            # A line that mixes NUL with non-NUL content is not a harmless
            # tail, even when it is unrelated to the evidence lines.
            mixed_nul_log = write_evidence_log(
                directory, "direction-mixed-nul",
                clean_body * "warning: \0 unrelated MPI note\n")
            ok, _, _ = run_evidence_check(
                definitions, DIRECTION_CALL, "101", mixed_nul_log, "mixed_r2c_even", reason)
            @test !ok

            rejections = [
                ("status 0", "0", clean_log, "mixed_r2c_even", reason),
                ("status 124", "124", clean_log, "mixed_r2c_even", reason),
                ("status 137", "137", clean_log, "mixed_r2c_even", reason),
                ("wrong last case", "101",
                 write_evidence_log(directory, "direction-last-case",
                     direction_log(["mixed_r2c_even", "c2c_2d_3x4_forward-backward"], reason)),
                 "mixed_r2c_even", reason),
                ("wrong reason", "101", clean_log, "mixed_r2c_even", "direction forward real"),
                ("wrong failed test", "101",
                 write_evidence_log(directory, "direction-wrong-test",
                     direction_log(["mixed_r2c_even"], reason;
                                   failed_name = "fftw_reference_matrix")),
                 "mixed_r2c_even", reason),
                ("missing test failure", "101",
                 write_evidence_log(directory, "direction-no-result",
                     direction_log(["mixed_r2c_even"], reason; include_result = false)),
                 "mixed_r2c_even", reason),
                ("missing start marker", "101",
                 write_evidence_log(directory, "direction-no-start",
                     direction_log(String[], reason; include_start = false)),
                 "", "actual="),
                ("compile failure", "101",
                 write_evidence_log(directory, "direction-compile",
                     "error: could not compile pencil-fft\n"),
                 "", "could not compile"),
            ]
            @testset "rejects $label" for (label, status, path, case_name, wanted) in rejections
                ok, _, err = run_evidence_check(
                    definitions, DIRECTION_CALL, status, path, case_name, wanted)
                ok && println(err)
                @test !ok
            end

            # Every negative condition above stays rejected when the real MPI
            # failure shape is appended: an unrelated warning LF and then a
            # NUL-only tail after the last LF.
            @testset "rejects $label with a trailing NUL-only tail" for (label, status, path, case_name, wanted) in rejections
                tail_path = write_evidence_log_with_tail(
                    directory, "direction-tail-" * replace(label, " " => "-"),
                    path, UNRELATED_NUL_TAIL)
                ok, _, err = run_evidence_check(
                    definitions, DIRECTION_CALL, status, tail_path, case_name, wanted)
                ok && println(err)
                @test !ok
            end

            # NUL inside a critical evidence token must stay fail-closed, and a
            # later critical line must not be hidden by earlier correct lines.
            critical_nul = [
                ("case token",
                 replace(clean_body, "case=mixed_r2c_even" => "case=mixed_\0r2c_even")),
                ("reason line",
                 replace(clean_body, "direction backward real:" => "direction backward\0 real:")),
                ("start line",
                 replace(clean_body,
                     "STARTED case=mixed_r2c_even\n" => "STARTED case=mixed_r2c_even\0\n")),
                ("failed line",
                 replace(clean_body, "test result: FAILED." => "test result: FAILED.\0")),
                ("later critical line", clean_body *
                 "PENCIL_FFTW_DIRECTION_REFERENCE_STARTED case=mixed_\0r2c_even\n"),
            ]
            @testset "rejects NUL in $label" for (label, body) in critical_nul
                path = write_evidence_log(
                    directory, "direction-nul-" * replace(label, " " => "-"), body)
                ok, _, _ = run_evidence_check(
                    definitions, DIRECTION_CALL, "101", path, "mixed_r2c_even", reason)
                @test !ok
            end
        end

        @testset "base corruption evidence" begin
            context = "mixed C2C forward"
            clean_body = corruption_log(; context = context)
            clean_log = write_evidence_log(directory, "corruption-clean", clean_body)

            @testset "accepts status $status corruption rejection" for status in ("101", "1")
                ok, _, err = run_evidence_check(
                    definitions, CORRUPTION_CALL, status, clean_log, context)
                ok || println(err)
                @test ok
            end

            nul_log = write_evidence_log(
                directory, "corruption-trailing-nul", clean_body,
                "Open MPI session cleanup: unrelated warning text\n\0")
            ok, _, err = run_evidence_check(
                definitions, CORRUPTION_CALL, "101", nul_log, context)
            ok || println("CM_REFERENCE_NUL_LOG_EVIDENCE: a valid corruption rejection ",
                          "with a trailing NUL-only tail was refused: ", err)
            @test ok

            rejections = [
                ("status 0", "0", clean_log, context),
                ("wrong comparison context", "101", clean_log, "mixed R2C backward"),
                ("missing start marker", "101",
                 write_evidence_log(directory, "corruption-no-start",
                     corruption_log(; context = context, include_start = false)),
                 context),
                ("missing actual", "101",
                 write_evidence_log(directory, "corruption-no-actual",
                     corruption_log(; context = context, actual = false)),
                 context),
                ("missing expected", "101",
                 write_evidence_log(directory, "corruption-no-expected",
                     corruption_log(; context = context, expected = false)),
                 context),
                ("missing bound", "101",
                 write_evidence_log(directory, "corruption-no-bound",
                     corruption_log(; context = context, bound = false)),
                 context),
                ("missing test failure", "101",
                 write_evidence_log(directory, "corruption-no-result",
                     corruption_log(; context = context, include_result = false)),
                 context),
                ("wrong failed test", "101",
                 write_evidence_log(directory, "corruption-wrong-test",
                     corruption_log(; context = context,
                                    failed_name = "fftw_direction_reference_parser")),
                 context),
            ]
            @testset "rejects $label" for (label, status, path, wanted) in rejections
                ok, _, err = run_evidence_check(
                    definitions, CORRUPTION_CALL, status, path, wanted)
                ok && println(err)
                @test !ok
            end

            @testset "rejects $label with a trailing NUL-only tail" for (label, status, path, wanted) in rejections
                tail_path = write_evidence_log_with_tail(
                    directory, "corruption-tail-" * replace(label, " " => "-"),
                    path, UNRELATED_NUL_TAIL)
                ok, _, err = run_evidence_check(
                    definitions, CORRUPTION_CALL, status, tail_path, wanted)
                ok && println(err)
                @test !ok
            end
        end

        @testset "rank marker evidence" begin
            marker = "PENCIL_FFTW_DIRECTION_REFERENCE_RAN_RANK"
            fields = "fixtures=5 configurations=40"
            @testset "accepts zero-based ranks with a trailing NUL tail for $ranks rank(s)" for ranks in (1, 4, 6)
                body = rank_log(marker, 0:(ranks - 1), fields)
                path = write_evidence_log(
                    directory, "rank-valid-$ranks", body,
                    "Open MPI session cleanup: unrelated warning text\n\0")
                ok, _, err = run_evidence_check(
                    definitions, RANK_CALL, path, marker, ranks, fields)
                ok || println("CM_REFERENCE_NUL_LOG_EVIDENCE: a valid rank marker log ",
                              "for $ranks rank(s) with a trailing NUL-only tail was ",
                              "refused: ", err)
                @test ok
            end

            rejections = [
                ("legacy rank 0 only for 4 ranks", 4, [0], fields, fields),
                ("one-based single rank", 1, [1], fields, fields),
                ("one-based ranks 1 to 4", 4, 1:4, fields, fields),
                ("missing rank 2 of 4", 4, [0, 1, 3], fields, fields),
                ("duplicate rank 2 of 4", 4, [0, 1, 2, 2], fields, fields),
                ("out-of-range rank 4 of 4", 4, [0, 1, 2, 4], fields, fields),
                ("extra marker for 4 ranks", 4, 0:4, fields, fields),
                ("wrong fields for 4 ranks", 4, 0:3,
                 "fixtures=5 configurations=39", fields),
            ]
            @testset "rejects $label" for (label, ranks, marker_ranks, log_fields, wanted) in rejections
                body = rank_log(marker, marker_ranks, log_fields)
                path = write_evidence_log(
                    directory, "rank-" * replace(label, " " => "-"), body)
                ok, _, err = run_evidence_check(
                    definitions, RANK_CALL, path, marker, ranks, wanted)
                ok && println(err)
                @test !ok
            end

            @testset "rejects $label with a trailing NUL-only tail" for (label, ranks, marker_ranks, log_fields, wanted) in rejections
                body = rank_log(marker, marker_ranks, log_fields)
                path = write_evidence_log(
                    directory, "rank-tail-" * replace(label, " " => "-"), body,
                    UNRELATED_NUL_TAIL)
                ok, _, err = run_evidence_check(
                    definitions, RANK_CALL, path, marker, ranks, wanted)
                ok && println(err)
                @test !ok
            end

            # A NUL inside the critical per-rank marker must fail closed rather
            # than count as a valid rank line.
            nul_body = replace(
                rank_log(marker, 0:3, fields),
                "$marker rank=1 " => "$marker rank=1\0 ")
            nul_path = write_evidence_log(directory, "rank-nul-critical", nul_body)
            ok, _, _ = run_evidence_check(
                definitions, RANK_CALL, nul_path, marker, 4, fields)
            @test !ok
        end
    end
end
