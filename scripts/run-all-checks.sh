#!/usr/bin/env bash
#
# rms-hst-pipeline - Run All Checks Script
#
# This script runs linting, the pytest suite, the documentation build, and Markdown
# lint as separate checks. In parallel mode all requested checks run concurrently. It
# follows scripts/run-all-checks.sh in rms-oops; the gates and their arguments match
# .github/workflows/run-lint.yml and run-tests.yml.
#
# Usage:
#   ./scripts/run-all-checks.sh [options]
#
# Options:
#   -p, --parallel         Run all requested checks in parallel (default)
#   -s, --sequential       Run all requested checks sequentially
#   -c, --code             Run all code checks (sets each RUN_* code flag true)
#   -m, --markdown         Run only PyMarkdown (RUN_PYMARKDOWN)
#   --flake8               Run flake8 only, i.e. the continuation-line checks
#                          (may combine with other --* flags)
#   --ruff-check           Run ruff check only
#   --mypy                 Run mypy only (the tests; src has no annotations)
#   --pyroma               Run pyroma only
#   --bandit               Run bandit only
#   --vulture              Run vulture only
#   --sphinx               Build the documentation only
#   --pytest               Run the test suite only, without the `network` and
#                          `targets_data` tests, as run-tests.yml does
#   --coverage             Run that test suite with a coverage report instead
#                          (not part of a full run)
#   --pytest-network       Run the `network` tests only: they query MAST live and
#                          take minutes (not part of a full run; see CLAUDE.md)
#   --pip-audit            Run pip-audit only
#   --pymarkdown           Run PyMarkdown scan only
#   -h, --help             Show this help message
#
# Requires the virtualenv created by ./scripts/setup-venv.sh.
#
# Environment:
#   VENV or VENV_PATH        Path to virtualenv (default: $PROJECT_ROOT/venv)
#   CLEANUP_GRACE_PERIOD     Seconds to wait for graceful shutdown (default: 5)
#
#   The tests import the package, which reads HST_STAGING, HST_PIPELINE, and
#   HST_BUNDLES at import time; without them every pytest check fails at collection,
#   which is an environment problem rather than a code defect.
#
#   RUN_* (set by this script from CLI or full-run defaults): RUN_FLAKE8,
#   RUN_RUFF_CHECK, RUN_MYPY, RUN_PYROMA, RUN_BANDIT, RUN_VULTURE, RUN_PYTEST,
#   RUN_COVERAGE, RUN_PYTEST_NETWORK, RUN_PIP_AUDIT, RUN_SPHINX, RUN_PYMARKDOWN
#
#   Per-check toggles (true/false). Each check runs only if both RUN_* and
#   ENABLE_* are true (RUN_* from CLI or defaults below; ENABLE_* from env):
#     ENABLE_FLAKE8            continuation-line checks only (default: true)
#     ENABLE_RUFF_CHECK        the linter of record (default: true)
#     ENABLE_MYPY              the tests only (default: true)
#     ENABLE_PYROMA            packaging metadata, --min=10 (default: true)
#     ENABLE_BANDIT            security scan of src (default: true)
#     ENABLE_VULTURE           dead code in src (default: true)
#     ENABLE_PYTEST            the test suite (default: true)
#     ENABLE_COVERAGE          the test suite with coverage (default: true)
#     ENABLE_PYTEST_NETWORK    the MAST tests (default: true)
#     ENABLE_PIP_AUDIT         (default: false)
#     ENABLE_SPHINX            documentation build, warnings as errors
#                              (default: true)
#     ENABLE_PYMARKDOWN        PyMarkdown scan (default: true)
#
#   pip-audit stays off by default: it reports advisories against dependencies this
#   repository does not control, and .github/workflows/audit.yml runs it weekly
#   instead of against a diff. PyMarkdown is on, because run-lint.yml enforces it.
#
#   `ruff format` is deliberately absent. The house style aligns assignments,
#   imports, and trailing comments in columns, which the formatter would undo;
#   [tool.ruff.format] records the quote style for anyone running it by hand.
#
#   rms-oops also runs stubtest. This repository has no .pyi stubs, so there is
#   nothing for it to check.
#
# Checks (each run separately):
#   Code:     ruff check (the linter of record), flake8 (the continuation-line
#             checks alone), mypy, pyroma, bandit, vulture, the pytest suite, and
#             optionally pip-audit, coverage, and the network tests.
#   Docs:     sphinx -W -n -E -b html docs docs/_build/html
#   Markdown: pymarkdown scan README.md CONTRIBUTING.md CLAUDE.md
#
# The CI workflow run-tests.yml runs the same pytest suite with coverage, on a
# matrix of operating systems and Python versions. Keep the two in step if either
# changes.
#
# Exit codes:
#   0 - All requested checks passed
#   1 - One or more checks failed
#

set -euo pipefail

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
BOLD='\033[1m'
RESET='\033[0m'

# Default options
PARALLEL=true
RUN_FLAKE8=false
RUN_RUFF_CHECK=false
RUN_MYPY=false
RUN_PYROMA=false
RUN_BANDIT=false
RUN_VULTURE=false
RUN_PYTEST=false
RUN_COVERAGE=false
RUN_PYTEST_NETWORK=false
RUN_PIP_AUDIT=false
RUN_SPHINX=false
RUN_PYMARKDOWN=false
SCOPE_SPECIFIED=false

# Per-check defaults (override by exporting before invoking this script, or
# permanently change here)
: "${ENABLE_FLAKE8:=true}"
: "${ENABLE_RUFF_CHECK:=true}"
: "${ENABLE_MYPY:=true}"
: "${ENABLE_PYROMA:=true}"
: "${ENABLE_BANDIT:=true}"
: "${ENABLE_VULTURE:=true}"
: "${ENABLE_PYTEST:=true}"
: "${ENABLE_COVERAGE:=true}"
: "${ENABLE_PYTEST_NETWORK:=true}"
: "${ENABLE_PIP_AUDIT:=false}"
: "${ENABLE_SPHINX:=true}"
: "${ENABLE_PYMARKDOWN:=true}"

# Get script directory and project root
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
VENV="${VENV:-${VENV_PATH:-$PROJECT_ROOT/venv}}"

# Track failures and final exit code
FAILED_CHECKS=()
EXIT_CODE=0

# Temp directory for parallel output and status files
TEMP_DIR=$(mktemp -d)

# Grace period (seconds) before SIGKILL after SIGTERM
CLEANUP_GRACE_PERIOD=${CLEANUP_GRACE_PERIOD:-5}
if ! echo "$CLEANUP_GRACE_PERIOD" | grep -qE '^[0-9]+$'; then
    echo "Error: CLEANUP_GRACE_PERIOD must be a non-negative integer (got: $CLEANUP_GRACE_PERIOD)" >&2
    exit 1
fi

_wait_or_kill() {
    local pid=$1
    [ -z "$pid" ] && return 0
    kill -TERM "$pid" 2>/dev/null || true
    local waited=0
    while [ "$waited" -lt "$CLEANUP_GRACE_PERIOD" ]; do
        kill -0 "$pid" 2>/dev/null || break
        sleep 1
        waited=$((waited + 1))
    done
    if kill -0 "$pid" 2>/dev/null; then
        kill -KILL "$pid" 2>/dev/null || true
    fi
    wait "$pid" 2>/dev/null || true
    return 0
}

_cleanup() {
    rm -rf "$TEMP_DIR"
}

# On INT/TERM: kill all background check jobs with grace period, then exit
_cleanup_and_exit() {
    local sig_code=$1
    local pids
    pids=$(jobs -p)
    if [ -n "$pids" ]; then
        for pid in $pids; do
            _wait_or_kill "$pid"
        done
    fi
    _cleanup
    exit "$sig_code"
}
trap '_cleanup_and_exit 130' SIGINT
trap '_cleanup_and_exit 143' SIGTERM
trap _cleanup EXIT

print_header() {
    echo -e "\n${BOLD}${BLUE}===================================================${RESET}"
    echo -e "${BOLD}${BLUE}  $1${RESET}"
    echo -e "${BOLD}${BLUE}===================================================${RESET}\n"
}

print_section() {
    echo -e "\n${BOLD}${YELLOW}>>> $1${RESET}\n"
}

print_success() {
    echo -e "${GREEN}✓${RESET} $1"
}

print_error() {
    echo -e "${RED}✗${RESET} $1"
}

print_info() {
    echo -e "${BLUE}ℹ${RESET} $1"
}

show_usage() {
    sed -n '/^# Usage:/,/^# Exit codes:/p' "$0" | sed 's/^# //g' | sed 's/^#//g'
}

# Parse command line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        -p|--parallel)
            PARALLEL=true
            shift
            ;;
        -s|--sequential)
            PARALLEL=false
            shift
            ;;
        -c|--code)
            RUN_FLAKE8=true
            RUN_RUFF_CHECK=true
            RUN_MYPY=true
            RUN_PYROMA=true
            RUN_BANDIT=true
            RUN_VULTURE=true
            RUN_PYTEST=true
            RUN_PIP_AUDIT=true
            SCOPE_SPECIFIED=true
            shift
            ;;
        -m|--markdown)
            RUN_PYMARKDOWN=true
            SCOPE_SPECIFIED=true
            shift
            ;;
        --flake8)
            RUN_FLAKE8=true
            SCOPE_SPECIFIED=true
            shift
            ;;
        --mypy)
            RUN_MYPY=true
            SCOPE_SPECIFIED=true
            shift
            ;;
        --pyroma)
            RUN_PYROMA=true
            SCOPE_SPECIFIED=true
            shift
            ;;
        --bandit)
            RUN_BANDIT=true
            SCOPE_SPECIFIED=true
            shift
            ;;
        --vulture)
            RUN_VULTURE=true
            SCOPE_SPECIFIED=true
            shift
            ;;
        --sphinx)
            RUN_SPHINX=true
            SCOPE_SPECIFIED=true
            shift
            ;;
        --ruff-check)
            RUN_RUFF_CHECK=true
            SCOPE_SPECIFIED=true
            shift
            ;;
        --pytest)
            RUN_PYTEST=true
            SCOPE_SPECIFIED=true
            shift
            ;;
        --coverage)
            RUN_COVERAGE=true
            SCOPE_SPECIFIED=true
            shift
            ;;
        --pytest-network)
            RUN_PYTEST_NETWORK=true
            SCOPE_SPECIFIED=true
            shift
            ;;
        --pip-audit)
            RUN_PIP_AUDIT=true
            SCOPE_SPECIFIED=true
            shift
            ;;
        --pymarkdown)
            RUN_PYMARKDOWN=true
            SCOPE_SPECIFIED=true
            shift
            ;;
        -h|--help)
            show_usage
            exit 0
            ;;
        *)
            echo -e "${RED}Error: Unknown option: $1${RESET}" >&2
            show_usage
            exit 1
            ;;
    esac
done

# Default: run all checks (each RUN_* true; ENABLE_* still filters per repo). Coverage
# repeats the test suite and the network tests query MAST, so both are opt-in.
if [ "$SCOPE_SPECIFIED" = false ]; then
    RUN_FLAKE8=true
    RUN_RUFF_CHECK=true
    RUN_MYPY=true
    RUN_PYROMA=true
    RUN_BANDIT=true
    RUN_VULTURE=true
    RUN_PYTEST=true
    RUN_PIP_AUDIT=true
    RUN_SPHINX=true
    RUN_PYMARKDOWN=true
fi

START_TIME=$(date +%s)

print_header "rms-hst-pipeline - Running All Checks"

if [ "$PARALLEL" = true ]; then
    print_info "Running checks in PARALLEL mode"
else
    print_info "Running checks in SEQUENTIAL mode"
fi

# True if at least one code check is both selected (RUN_*) and enabled (ENABLE_*).
_code_checks_any_scheduled() {
    [ "$RUN_FLAKE8" = true ] && [ "$ENABLE_FLAKE8" = true ] && return 0
    [ "$RUN_RUFF_CHECK" = true ] && [ "$ENABLE_RUFF_CHECK" = true ] && return 0
    [ "$RUN_PYTEST" = true ] && [ "$ENABLE_PYTEST" = true ] && return 0
    [ "$RUN_COVERAGE" = true ] && [ "$ENABLE_COVERAGE" = true ] && return 0
    [ "$RUN_PYTEST_NETWORK" = true ] && [ "$ENABLE_PYTEST_NETWORK" = true ] && return 0
    [ "$RUN_PIP_AUDIT" = true ] && [ "$ENABLE_PIP_AUDIT" = true ] && return 0
    [ "$RUN_MYPY" = true ] && [ "$ENABLE_MYPY" = true ] && return 0
    [ "$RUN_PYROMA" = true ] && [ "$ENABLE_PYROMA" = true ] && return 0
    [ "$RUN_BANDIT" = true ] && [ "$ENABLE_BANDIT" = true ] && return 0
    [ "$RUN_VULTURE" = true ] && [ "$ENABLE_VULTURE" = true ] && return 0
    return 1
}

# ---- Code checks (flake8, ruff, mypy, pyroma, bandit, vulture, pytest, pip-audit) ----
run_code_checks() {
    local output_file="${1:-}"
    local status_file="${2:-}"

    if [ -n "$output_file" ]; then
        exec > "$output_file" 2>&1
    fi

    print_section "Code Checks"

    cd "$PROJECT_ROOT" || exit 1

    if ! _code_checks_any_scheduled; then
        print_info "No code checks scheduled (RUN_* and ENABLE_*); skipping code checks"
        return 0
    fi

    if [ ! -f "$VENV/bin/activate" ]; then
        print_error "Virtual environment not found at $VENV; run ./scripts/setup-venv.sh"
        [ -n "$status_file" ] && echo "Code - Virtual environment not found" >> "$status_file"
        return 1
    fi

    # shellcheck source=/dev/null
    source "$VENV/bin/activate"

    local failed=false
    local failed_checks=""

    if [ "$RUN_FLAKE8" = true ] && [ "$ENABLE_FLAKE8" = true ]; then
        # Ruff is the linter of record. It implements no rule in the E121-E133 range, so
        # the continuation-line indent checks come from flake8 and nothing else. `.flake8`
        # selects that range on its own, so the flag below only restates it; every other
        # check is ruff's. This is the same split rms-oops uses.
        print_info "Running flake8 (continuation-line checks only)..."
        if python -m flake8 --select=E12,E13 src tests; then
            print_success "Flake8 passed"
        else
            print_error "Flake8 failed"
            failed=true
            failed_checks="${failed_checks}Code - Flake8"$'\n'
        fi
    fi

    if [ "$RUN_RUFF_CHECK" = true ] && [ "$ENABLE_RUFF_CHECK" = true ]; then
        print_info "Running ruff check..."
        if python -m ruff check .; then
            print_success "Ruff check passed"
        else
            print_error "Ruff check failed"
            failed=true
            failed_checks="${failed_checks}Code - Ruff check"$'\n'
        fi
    fi

    if { [ "$RUN_PYTEST" = true ] && [ "$ENABLE_PYTEST" = true ]; } \
            || { [ "$RUN_COVERAGE" = true ] && [ "$ENABLE_COVERAGE" = true ]; } \
            || { [ "$RUN_PYTEST_NETWORK" = true ] && [ "$ENABLE_PYTEST_NETWORK" = true ]; }
    then
        local var
        for var in HST_STAGING HST_PIPELINE HST_BUNDLES; do
            if [ -z "${!var:-}" ]; then
                print_info "$var is not set; the pytest checks will fail at collection"
            fi
        done
    fi

    if [ "$RUN_PYTEST" = true ] && [ "$ENABLE_PYTEST" = true ]; then
        # The `network` tests query MAST live, and the `targets_data` tests need a source
        # checkout of rms-hst-targets; run-tests.yml deselects both.
        print_info "Running the test suite..."
        if python -m pytest -m "not network and not targets_data" tests; then
            print_success "Test suite passed"
        else
            print_error "Test suite failed"
            failed=true
            failed_checks="${failed_checks}Code - Test suite"$'\n'
        fi
    fi

    if [ "$RUN_COVERAGE" = true ] && [ "$ENABLE_COVERAGE" = true ]; then
        print_info "Running the test suite with coverage..."
        if python -m pytest -m "not network and not targets_data" --cov=src \
                --cov-report=term-missing --cov-report=html tests; then
            print_success "Coverage run passed"
        else
            print_error "Coverage run failed"
            failed=true
            failed_checks="${failed_checks}Code - Coverage"$'\n'
        fi
    fi

    if [ "$RUN_PYTEST_NETWORK" = true ] && [ "$ENABLE_PYTEST_NETWORK" = true ]; then
        # Not parallelized: test_pipeline_run rebuilds the program directories under
        # HST_PIPELINE and HST_BUNDLES in setup_method, so concurrent workers collide.
        print_info "Running the network tests (MAST)..."
        if python -m pytest -m network -v -n 0 tests; then
            print_success "Network tests passed"
        else
            print_error "Network tests failed"
            failed=true
            failed_checks="${failed_checks}Code - Network tests"$'\n'
        fi
    fi

    if [ "$RUN_MYPY" = true ] && [ "$ENABLE_MYPY" = true ]; then
        # The tests only; src carries no annotations by house rule. The scope is set by
        # `files` in [tool.mypy].
        print_info "Running mypy on the tests..."
        if python -m mypy; then
            print_success "Mypy passed"
        else
            print_error "Mypy failed"
            failed=true
            failed_checks="${failed_checks}Code - Mypy"$'\n'
        fi
    fi

    if [ "$RUN_PYROMA" = true ] && [ "$ENABLE_PYROMA" = true ]; then
        print_info "Running pyroma..."
        if python -m pyroma --min=10 .; then
            print_success "Pyroma passed"
        else
            print_error "Pyroma failed"
            failed=true
            failed_checks="${failed_checks}Code - Pyroma"$'\n'
        fi
    fi

    if [ "$RUN_BANDIT" = true ] && [ "$ENABLE_BANDIT" = true ]; then
        print_info "Running bandit..."
        if python -m bandit -q -c pyproject.toml -r src; then
            print_success "Bandit passed"
        else
            print_error "Bandit failed"
            failed=true
            failed_checks="${failed_checks}Code - Bandit"$'\n'
        fi
    fi

    if [ "$RUN_VULTURE" = true ] && [ "$ENABLE_VULTURE" = true ]; then
        print_info "Running vulture..."
        if python -m vulture; then
            print_success "Vulture passed"
        else
            print_error "Vulture failed"
            failed=true
            failed_checks="${failed_checks}Code - Vulture"$'\n'
        fi
    fi

    if [ "$RUN_PIP_AUDIT" = true ] && [ "$ENABLE_PIP_AUDIT" = true ]; then
        print_info "Running pip-audit..."
        # The package itself is installed from this checkout, so it has no advisories.
        if python -m pip_audit --progress-spinner off --skip-editable; then
            print_success "Pip-audit passed"
        else
            print_error "Pip-audit failed"
            failed=true
            failed_checks="${failed_checks}Code - Pip-audit"$'\n'
        fi
    fi

    deactivate 2>/dev/null || true

    if [ "$failed" = true ]; then
        [ -n "$status_file" ] && printf '%s' "$failed_checks" >> "$status_file"
        return 1
    fi
    return 0
}

# ---- Documentation build (Sphinx) ----
run_docs_checks() {
    local output_file="${1:-}"
    local status_file="${2:-}"

    if [ -n "$output_file" ]; then
        exec > "$output_file" 2>&1
    fi

    print_section "Documentation (Sphinx)"

    cd "$PROJECT_ROOT" || exit 1

    if [ ! -f "$VENV/bin/activate" ]; then
        print_error "Virtual environment not found at $VENV; run ./scripts/setup-venv.sh"
        [ -n "$status_file" ] && echo "Docs - Virtual environment not found" >> "$status_file"
        return 1
    fi

    # shellcheck source=/dev/null
    source "$VENV/bin/activate"

    # -W turns every warning into an error, so a broken reference or an unparseable
    # docstring fails the build rather than scrolling past. -n adds nitpicky mode, which
    # reports every cross-reference that resolves to nothing. -E rebuilds from scratch,
    # so a stale cache cannot hide a warning that a previous run already reported.
    print_info "Building the documentation..."
    if python -m sphinx -W -n -E -b html docs docs/_build/html
    then
        print_success "Documentation build passed"
        deactivate 2>/dev/null || true
        return 0
    else
        print_error "Documentation build failed"
        [ -n "$status_file" ] && echo "Docs - Sphinx build" >> "$status_file"
        deactivate 2>/dev/null || true
        return 1
    fi
}

# ---- Markdown lint only (PyMarkdown) ----
run_markdown_checks() {
    local output_file="${1:-}"
    local status_file="${2:-}"

    if [ -n "$output_file" ]; then
        exec > "$output_file" 2>&1
    fi

    print_section "Markdown Lint (PyMarkdown)"

    cd "$PROJECT_ROOT" || exit 1

    if [ ! -f "$VENV/bin/activate" ]; then
        print_error "Virtual environment not found at $VENV; run ./scripts/setup-venv.sh"
        [ -n "$status_file" ] && echo "Markdown - Virtual environment not found" >> "$status_file"
        return 1
    fi

    # shellcheck source=/dev/null
    source "$VENV/bin/activate"

    print_info "Running PyMarkdown scan (README.md, CONTRIBUTING.md, CLAUDE.md)..."
    local scan_paths=()
    [ -f "README.md" ] && scan_paths+=("README.md")
    [ -f "CONTRIBUTING.md" ] && scan_paths+=("CONTRIBUTING.md")
    [ -f "CLAUDE.md" ] && scan_paths+=("CLAUDE.md")
    if [ ${#scan_paths[@]} -eq 0 ]; then
        print_info "No Markdown files/directories found to scan"
        deactivate 2>/dev/null || true
        return 0
    fi
    if python -m pymarkdown scan "${scan_paths[@]}"; then
        print_success "PyMarkdown scan passed"
        deactivate 2>/dev/null || true
        return 0
    else
        print_error "PyMarkdown scan failed"
        [ -n "$status_file" ] && echo "Markdown - PyMarkdown scan" >> "$status_file"
        deactivate 2>/dev/null || true
        return 1
    fi
}

# ---- Collect status from a status file into FAILED_CHECKS ----
_collect_status() {
    local status_file=$1
    if [ -f "$status_file" ]; then
        while IFS= read -r line; do
            [ -n "$line" ] && FAILED_CHECKS+=("$line")
        done < "$status_file"
    fi
}

# ---- Run requested checks ----
if [ "$PARALLEL" = true ]; then
    print_info "Running requested checks in parallel, please wait..."

    pids=()
    temp_files=()
    status_files=()

    if _code_checks_any_scheduled; then
        code_output="$TEMP_DIR/code.log"
        code_status="$TEMP_DIR/code.status"
        temp_files+=("$code_output")
        status_files+=("$code_status")
        run_code_checks "$code_output" "$code_status" &
        pids+=($!)
    fi

    if [ "$RUN_SPHINX" = true ] && [ "$ENABLE_SPHINX" = true ]; then
        docs_output="$TEMP_DIR/docs.log"
        docs_status="$TEMP_DIR/docs.status"
        temp_files+=("$docs_output")
        status_files+=("$docs_status")
        run_docs_checks "$docs_output" "$docs_status" &
        pids+=($!)
    fi

    if [ "$RUN_PYMARKDOWN" = true ] && [ "$ENABLE_PYMARKDOWN" = true ]; then
        markdown_output="$TEMP_DIR/markdown.log"
        markdown_status="$TEMP_DIR/markdown.status"
        temp_files+=("$markdown_output")
        status_files+=("$markdown_status")
        run_markdown_checks "$markdown_output" "$markdown_status" &
        pids+=($!)
    fi

    # Wait for all jobs; any non-zero exit sets EXIT_CODE=1
    for pid in "${pids[@]}"; do
        if ! wait "$pid"; then
            EXIT_CODE=1
        fi
    done

    # Collect named failures from status files
    for status_file in "${status_files[@]}"; do
        _collect_status "$status_file"
    done

    # Safety net: if any status file had content, ensure EXIT_CODE reflects it
    [ ${#FAILED_CHECKS[@]} -gt 0 ] && EXIT_CODE=1

    # Print all outputs in a fixed order
    echo ""
    for log_file in "${temp_files[@]}"; do
        [ -f "$log_file" ] && cat "$log_file"
    done
else
    # Sequential — pass a status file so FAILED_CHECKS is populated
    if _code_checks_any_scheduled; then
        code_status="$TEMP_DIR/code.status"
        if ! run_code_checks "" "$code_status"; then
            EXIT_CODE=1
        fi
        _collect_status "$code_status"
    fi

    if [ "$RUN_SPHINX" = true ] && [ "$ENABLE_SPHINX" = true ]; then
        docs_status="$TEMP_DIR/docs.status"
        if ! run_docs_checks "" "$docs_status"; then
            EXIT_CODE=1
        fi
        _collect_status "$docs_status"
    fi

    if [ "$RUN_PYMARKDOWN" = true ] && [ "$ENABLE_PYMARKDOWN" = true ]; then
        markdown_status="$TEMP_DIR/markdown.status"
        if ! run_markdown_checks "" "$markdown_status"; then
            EXIT_CODE=1
        fi
        _collect_status "$markdown_status"
    fi
fi

# ---- Summary ----
END_TIME=$(date +%s)
ELAPSED=$((END_TIME - START_TIME))
MINUTES=$((ELAPSED / 60))
ELAPSED_SECONDS=$((ELAPSED % 60))

print_header "Summary"

if [ "$EXIT_CODE" -eq 0 ]; then
    print_success "All checks passed!"
    echo -e "${GREEN}${BOLD}✓ SUCCESS${RESET} - All checks completed successfully"
else
    print_error "Some checks failed:"
    if [ ${#FAILED_CHECKS[@]} -eq 0 ]; then
        echo -e "  ${RED}✗${RESET} One or more checks failed (see output above)"
    else
        for check in "${FAILED_CHECKS[@]}"; do
            echo -e "  ${RED}✗${RESET} $check"
        done
        echo -e "${RED}${BOLD}✗ FAILURE${RESET} - ${#FAILED_CHECKS[@]} check(s) failed"
    fi
fi

echo ""
print_info "Total time: ${MINUTES}m ${ELAPSED_SECONDS}s"
echo ""

exit "$EXIT_CODE"
