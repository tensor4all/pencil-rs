# Static CLI-invocation contract for tools/fftw-reference/check.sh.
#
# The agreed policy is that every Julia process the checker starts runs with
# `--compiled-modules=no --startup-file=no --history-file=no` against the reused
# private depot.  This test reads the checker source and nothing else: it does
# not run check.sh, start Julia/MPI/FFTW, or consult a captured log.
#
# Discovery and judgement are separate.  Discovery scans the checker's small,
# literal shell grammar (words, single-quoted spans such as the multiline Julia
# `-e` bodies, double-quoted spans that may embed a `$(...)` substitution,
# comments, control operators and unquoted backslash-newline continuations) and
# classifies every reference to the Julia executable by word context: `command
# -v`, `[[ -x ]]`, diagnostics and the default variable are references, a
# command word is an invocation site, and anything else fails closed instead of
# being ignored.  Judgement then checks each site's own literal option words, so
# a flag that only appears in a comment, in an `-e` body or in a user argument
# cannot satisfy the contract.
using Test

const CHECK_SH = normpath(joinpath(@__DIR__, "..", "check.sh"))
const REQUIRED_JULIA_OPTIONS = (
    "--compiled-modules=no",
    "--startup-file=no",
    "--history-file=no",
)
const BODY_OR_SCRIPT_OPTIONS = ("-L", "-e", "--")
const EXPECTED_SITE_LINES = [74, 76, 83, 85, 87, 341, 385, 403, 421, 513]
const EXPECTED_REFERENCE_LINES = [33, 34, 45, 46]

struct ShellToken
    kind::Symbol
    text::String
    line::Int
end

struct JuliaSite
    line::Int
    executable::String
    options::Vector{String}
end

struct ReferenceUse
    line::Int
    context::String
end

# A shell word denotes the Julia executable when it is the checked-in launcher
# variable or a literal `julia` program name (bare or absolute).
function is_julia_executable(word)
    word in ("\$JULIA_BIN", "\${JULIA_BIN}", "\$JULIA", "\${JULIA}") && return true
    return basename(word) == "julia"
end

# Tokens keep the physical starting line, so a command word joined across a
# backslash-newline still reports the line where it starts.
function tokenize_shell(source)
    characters = collect(source)
    n = length(characters)
    tokens = ShellToken[]
    open_contexts = Tuple{Symbol, Symbol}[]   # (:sub | :paren, quoting to restore)
    quoting = :none
    word = Char[]
    word_line = 1
    i = 1
    line = 1

    append_character = function (character)
        isempty(word) && (word_line = line)
        push!(word, character)
        return nothing
    end
    flush_word = function ()
        isempty(word) || push!(tokens, ShellToken(:word, String(word), word_line))
        empty!(word)
        return nothing
    end

    while i <= n
        character = characters[i]
        if quoting === :single
            if character == '\''
                quoting = :none
            else
                character == '\n' && (line += 1)
                append_character(character)
            end
            i += 1
        elseif quoting === :double
            if character == '\\' && i < n && characters[i + 1] == '\n'
                line += 1
                i += 2
            elseif character == '\\' && i < n && characters[i + 1] in ('"', '\\', '$', '`')
                append_character(characters[i + 1])
                i += 2
            elseif character == '"'
                quoting = :none
                i += 1
            elseif character == '$' && i < n && characters[i + 1] == '('
                flush_word()
                push!(tokens, ShellToken(:op, ":(", line))
                push!(open_contexts, (:sub, :double))
                quoting = :none
                i += 2
            else
                character == '\n' && (line += 1)
                append_character(character)
                i += 1
            end
        elseif character == '\\' && i < n && characters[i + 1] == '\n'
            # Unquoted continuation: the command word and its options join.
            line += 1
            i += 2
        elseif character == '\\' && i < n
            append_character(characters[i + 1])
            i += 2
        elseif character == '\''
            quoting = :single
            i += 1
        elseif character == '"'
            quoting = :double
            i += 1
        elseif character == '#' && isempty(word)
            while i <= n && characters[i] != '\n'
                i += 1
            end
        elseif character == ' ' || character == '\t'
            flush_word()
            i += 1
        elseif character == '\n'
            flush_word()
            push!(tokens, ShellToken(:newline, "\n", line))
            line += 1
            i += 1
        elseif character == '$' && i < n && characters[i + 1] == '('
            flush_word()
            push!(tokens, ShellToken(:op, ":(", line))
            push!(open_contexts, (:sub, :none))
            i += 2
        elseif character == '$' && i < n && characters[i + 1] == '{'
            # Parameter expansion such as ${X:-y} is one word, not code.
            depth = 0
            j = i + 1
            while j <= n
                characters[j] == '{' && (depth += 1)
                characters[j] == '}' && (depth -= 1)
                characters[j] == '\n' && (line += 1)
                depth == 0 && break
                j += 1
            end
            for k in i:min(j, n)
                append_character(characters[k])
            end
            i = j + 1
        elseif character == ')'
            flush_word()
            if !isempty(open_contexts) && open_contexts[end][1] === :sub
                quoting = pop!(open_contexts)[2]
                push!(tokens, ShellToken(:op, ":)", line))
            else
                isempty(open_contexts) || pop!(open_contexts)
                push!(tokens, ShellToken(:op, ")", line))
            end
            i += 1
        elseif character in (';', '&', '|', '(', '{', '}', '<', '>')
            flush_word()
            pair = i < n ? string(character, characters[i + 1]) : ""
            if pair in ("&&", "||", ";;", ">>", "<<")
                push!(tokens, ShellToken(:op, pair, line))
                i += 2
            else
                character == '(' && push!(open_contexts, (:paren, :none))
                push!(tokens, ShellToken(:op, string(character), line))
                i += 1
            end
        else
            append_character(character)
            i += 1
        end
    end
    flush_word()
    return tokens
end

# Only the options that belong to this invocation count: stop at the script
# body (`-L`/`-e`), at `--`, or at the first non-option script argument.
function collect_options(tokens, site_index)
    options = String[]
    for token in tokens[(site_index + 1):end]
        token.kind === :word || break
        word = token.text
        if word in BODY_OR_SCRIPT_OPTIONS || !startswith(word, "-")
            break
        end
        push!(options, word)
    end
    return options
end

function scan_checker(source)
    tokens = tokenize_shell(source)
    sites = JuliaSite[]
    references = ReferenceUse[]
    unclassified = String[]
    open_substitutions = Symbol[]
    command_position = true
    current_command = ""
    in_test = false

    for (index, token) in enumerate(tokens)
        if token.kind === :newline
            command_position = true
            current_command = ""
            continue
        elseif token.kind === :op
            if token.text == ":("
                push!(open_substitutions, :sub)
                command_position = true
                current_command = ""
            elseif token.text == ":)"
                isempty(open_substitutions) || pop!(open_substitutions)
                command_position = false
            elseif token.text == "("
                push!(open_substitutions, :paren)
                command_position = true
                current_command = ""
            elseif token.text == ")"
                # A case-pattern terminator such as `*)` starts a command.
                isempty(open_substitutions) || pop!(open_substitutions)
                command_position = true
                current_command = ""
            elseif token.text in (";", ";;", "&&", "||", "|", "&", "{")
                command_position = true
                current_command = ""
            end
            continue
        end

        word = token.text
        if command_position
            if word in ("!", "if", "then", "else", "elif", "do", "while", "until", "time")
                continue
            elseif occursin(r"^[A-Za-z_][A-Za-z0-9_]*=", word)
                continue
            elseif word == "[["
                in_test = true
                command_position = false
                current_command = "[["
                continue
            end
            command_position = false
            current_command = word
            if is_julia_executable(word)
                push!(sites, JuliaSite(token.line, word, collect_options(tokens, index)))
            end
        elseif word == "]]"
            in_test = false
        elseif is_julia_executable(word)
            if in_test
                push!(references, ReferenceUse(token.line, "[[ -x ]] test"))
            elseif current_command == "command"
                push!(references, ReferenceUse(token.line, "command -v resolution"))
            elseif current_command == "printf"
                push!(references, ReferenceUse(token.line, "diagnostic message"))
            else
                context = isempty(current_command) ? "no command" : repr(current_command)
                push!(unclassified,
                      "line $(token.line): executable reference $(repr(word)) in $context context")
            end
        end
    end
    return (; sites, references, unclassified)
end

function julia_option_violations(site)
    problems = String[]
    for required in REQUIRED_JULIA_OPTIONS
        family = first(split(required, "="))
        supplied = filter(
            option -> option == family || startswith(option, family * "="),
            site.options,
        )
        length(supplied) == 1 && supplied[1] == required && continue
        detail = isempty(supplied) ? "missing" : "found " * join(supplied, ", ")
        push!(problems,
              "line $(site.line): $(site.executable) requires exactly one $(required) " *
              "word before -L/-e/--/script arguments ($(detail))")
    end
    return problems
end

@testset "check.sh Julia CLI invocation contract" begin
    scan = scan_checker(read(CHECK_SH, String))

    @testset "discovers every real Julia CLI site and no impostor" begin
        @test length(scan.sites) == length(EXPECTED_SITE_LINES)
        @test [site.line for site in scan.sites] == EXPECTED_SITE_LINES
        @test isempty(scan.unclassified)
        @test [reference.line for reference in scan.references] == EXPECTED_REFERENCE_LINES
        @test all(site -> !isempty(site.options), scan.sites)
    end

    violations = String[]
    for site in scan.sites
        append!(violations, julia_option_violations(site))
    end
    conforming = count(site -> isempty(julia_option_violations(site)), scan.sites)
    println("CM_JULIA_INVOCATION_CONTRACT sites=", length(scan.sites),
            " conforming=", conforming,
            " violations=", length(violations),
            " unclassified=", length(scan.unclassified),
            " references=", length(scan.references))
    foreach(println, violations)

    @testset "each site sets all three flags as literal words before its body" begin
        @test isempty(violations)
    end
end
