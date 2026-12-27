#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 BLIS_NUM_THREADS=1 RCPP_PARALLEL_NUM_THREADS=1 R_DATATABLE_NUM_THREADS=1
if [[ -n "${PYTHON_BIN:-}" ]]; then py="$PYTHON_BIN"
elif [[ -x .venv/bin/python ]]; then py=.venv/bin/python
elif command -v python >/dev/null; then py=python
else py=python3
fi
command_name=${1:-verify}
if (( $# )); then shift; fi

case "$command_name" in
    verify) "$py" -m experiments.verify ;;
    setup)
        "$py" -m experiments.setup_baselines "$@"
        CURL_HOME="$PWD/configs/setup" "$py" -m experiments.setup_moc ;;
    test) "$py" -m unittest discover -s tests "$@" ;;
    preprocess) "$py" -m experiments.prepare_benchmarks "$@" ;;
    train)
        "$py" -m experiments.train_models --dataset adult
        "$py" -m experiments.train_models --dataset german_credit
        "$py" -m experiments.fit_benchmarks "$@" ;;
    main|ablation) "$py" -m experiments.run "$command_name" "$@" ;;
    full) "$py" -m experiments.full "$@" ;;
    runtime) "$py" -m experiments.runtime.run "$@" ;;
    statistics|tables|report)
        "$py" -m experiments.reporting.statistics_final "$@"
        if [[ "$command_name" == report ]]; then
            "$py" -m experiments.build_figures "$@"
            if [[ "${1:-}" == --local ]]; then
                echo "Report complete. See reproduced/controlled/."
            else
                echo "Report complete. See results/statistics/, results/tables/ and results/figures/."
            fi
        fi ;;
    figures) "$py" -m experiments.build_figures "$@" ;;
    *) echo 'See README.md for commands.' >&2; exit 2 ;;
esac
