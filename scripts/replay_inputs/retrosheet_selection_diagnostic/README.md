# Exact record selection and run totals on the same Retrosheet cases

> The information used here was obtained free of
> charge from and is copyrighted by Retrosheet.  Interested
> parties may contact Retrosheet at "www.retrosheet.org".

Reuse the frozen SmolLM3 and earlier full-bank scores. A typed parser selects the one displayed record whose date, home team, away team and game slot match the query. The selected-line arm keeps the original query, main framing, A/B options, score values and matching line. The runs-only arm shows just the two original team codes and integer totals with the same winner/loser request. The reader compares totals. [Fidelity scope](protocol.json) · [Original frozen bank](../retrosheet_frozen_reader_comparison/README.md)

| Presentation | Strict winner changes | Strict stable controls |
| --- | ---: | ---: |
| Full bank | 0/12 | 1/8 |
| Exact selected record | 0/12 | 1/8 |
| Runs-only presentation | 6/12 | 2/8 |

The preregistered exact selected-line comparison misses with a zero paired difference. Runs-only is secondary and changes presentation and metadata together. Its 87.5% pooled changed-query accuracy shows that at least some of these fixed examples are solvable by the same reader once the scoreboard is shown directly. The experiment reuses the original held cases as a matched diagnostic. Record-order rows become repeated presentations after reducing to one line, while inference and strict aggregation retain the same layout. [Aggregate](receipts/aggregate.json)

~~~sh
export PYTHONPATH=scripts/replay_inputs/retrosheet_frozen_reader_comparison/apple
tool=scripts/replay_inputs/retrosheet_selection_diagnostic
python3.11 -B "$tool/selection.py" fixture
python3.11 -B "$tool/selection.py" score --source "$PARENT_PRIVATE" --work "$WORK" --loader "$METAL_LOADER" --model "$MODEL"
python3.11 -B "$tool/selection.py" grade --source "$PARENT_PRIVATE" --work "$WORK"
~~~

The local receipt contains aggregates and source hashes. The private scores and original rows remain in separate working files.
