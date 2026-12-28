import logging

from collections import defaultdict
from pathlib import Path

from rich.console import Console
from rich.logging import RichHandler
from rich.panel import Panel
from rich.table import Table


console = Console()


def configure_logging() -> None:

    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
        handlers=[
            RichHandler(
                console=console,
                show_time=False,
                show_path=False,
                rich_tracebacks=True,
            )
        ],
        force=True,
    )

    logging.getLogger("httpx").setLevel(
        logging.WARNING
    )

    logging.getLogger("httpcore").setLevel(
        logging.WARNING
    )


def print_header(
    title: str,
    subtitle: str,
) -> None:

    console.print()

    console.print(
        Panel(
            f"[bold cyan]{title}[/bold cyan]\n"
            f"[dim]{subtitle}[/dim]",
            border_style="cyan",
            expand=False,
            padding=(1, 3),
        )
    )

    console.print()


def print_retrieval_report(
    baseline: dict,
) -> None:

    summary = baseline["summary"]

    scenarios = defaultdict(list)

    for result in baseline["results"]:
        scenarios[result["scenario"]].append(
            result
        )

    table = Table(
        title="Retrieval Evaluation by Scenario",
        header_style="bold cyan",
        border_style="dim",
        show_lines=True,
    )

    table.add_column("Scenario")
    table.add_column("Queries", justify="right")
    table.add_column("Passed", justify="right")
    table.add_column("Failed", justify="right")
    table.add_column("Status", justify="center")

    for scenario, results in scenarios.items():

        total = len(results)

        passed = sum(
            result["passed"]
            for result in results
        )

        failed = total - passed

        status = (
            "[green]PASS[/green]"
            if failed == 0
            else "[red]FAIL[/red]"
        )

        table.add_row(
            scenario.replace("_", " ").title(),
            str(total),
            str(passed),
            str(failed),
            status,
        )

    console.print()
    console.print(table)

    summary_table = Table(
        title="Evaluation Summary",
        header_style="bold cyan",
        border_style="dim",
    )

    summary_table.add_column("Metric")
    summary_table.add_column(
        "Result",
        justify="right",
    )

    total = summary["total_queries"]
    passed = summary["passed_queries"]
    failed = summary["failed_queries"]

    success_rate = (
        passed / total * 100
        if total
        else 0
    )

    summary_table.add_row(
        "Total queries",
        str(total),
    )

    summary_table.add_row(
        "Passed queries",
        f"[green]{passed}[/green]",
    )

    summary_table.add_row(
        "Failed queries",
        str(failed),
    )

    summary_table.add_row(
        "Unique query embeddings",
        str(summary["unique_query_embeddings"]),
    )

    summary_table.add_row(
        "Filter violations",
        str(summary["filter_violations"]),
    )

    summary_table.add_row(
        "Correct empty results",
        f"{summary['correct_empty_results']}/"
        f"{summary['expected_empty_queries']}",
    )

    summary_table.add_row(
        "Success rate",
        f"{success_rate:.1f}%",
    )

    console.print()
    console.print(summary_table)
    console.print()


def print_success(
    message: str,
    output_path: Path,
) -> None:

    console.print(
        Panel(
            f"[bold green]{message}[/bold green]\n\n"
            f"[dim]Output: {output_path}[/dim]",
            border_style="green",
            expand=False,
        )
    )

    console.print()

def print_data_integrity_report(
    baseline: dict,
) -> None:

    summary = baseline["summary"]

    table = Table(
        title="Data Integrity Summary",
        header_style="bold cyan",
        border_style="dim",
    )

    table.add_column("Metric")

    table.add_column(
        "Result",
        justify="right",
    )

    total = summary["total_products"]
    embedded = summary["embedded_products"]
    missing = summary["missing_embeddings"]
    invalid_dimensions = summary["invalid_dimensions"]
    invalid_vectors = summary["invalid_vectors"]
    unique_ids = summary["unique_ids"]

    table.add_row(
        "Total products",
        str(total),
    )

    table.add_row(
        "Embedded products",
        f"[{'green' if embedded == total and total > 0 else 'red'}]"
        f"{embedded}[/]",
    )

    table.add_row(
        "Missing embeddings",
        f"[{'green' if missing == 0 else 'red'}]"
        f"{missing}[/]",
    )

    table.add_row(
        "Expected embedding dimension",
        str(summary["expected_dimension"]),
    )

    table.add_row(
        "Invalid dimensions",
        f"[{'green' if invalid_dimensions == 0 else 'red'}]"
        f"{invalid_dimensions}[/]",
    )

    table.add_row(
        "Invalid vectors",
        f"[{'green' if invalid_vectors == 0 else 'red'}]"
        f"{invalid_vectors}[/]",
    )

    table.add_row(
        "Unique product IDs",
        f"[{'green' if unique_ids == total and total > 0 else 'red'}]"
        f"{unique_ids}[/]",
    )

    console.print()
    console.print(table)
    console.print()
