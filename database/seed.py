import argparse
import asyncio
import logging
import random

from datetime import date, timedelta
from time import perf_counter

import psycopg

from faker import Faker
from psycopg.conninfo import make_conninfo

from app.config import settings
from database.product_generator import ProductGenerator


logger = logging.getLogger(__name__)


LOCATIONS = [
    ("New York", "NY"),
    ("Los Angeles", "CA"),
    ("San Francisco", "CA"),
    ("San Diego", "CA"),
    ("Chicago", "IL"),
    ("Houston", "TX"),
    ("Dallas", "TX"),
    ("Austin", "TX"),
    ("Miami", "FL"),
    ("Orlando", "FL"),
    ("Seattle", "WA"),
    ("Boston", "MA"),
    ("Denver", "CO"),
    ("Phoenix", "AZ"),
    ("Atlanta", "GA"),
    ("Portland", "OR"),
    ("Philadelphia", "PA"),
    ("Detroit", "MI"),
    ("Las Vegas", "NV"),
    ("Charlotte", "NC"),
]


START_DATE = date(2023, 1, 1)
END_DATE = date(2026, 12, 1)

BATCH_SIZE = 1000


def generate_customers(
    count: int,
    seed: int,
    rng: random.Random,
) -> list[tuple]:

    fake = Faker("en_US")
    fake.seed_instance(seed)

    customers = []

    for index in range(1, count + 1):

        city, state = rng.choice(LOCATIONS)

        customers.append(
            (
                fake.name(),
                f"customer{index:06d}@example.com",
                city,
                state,
            )
        )

    return customers


def generate_invoices(
    count: int,
    customer_ids: list[int],
    rng: random.Random,
) -> list[tuple]:

    invoices = []

    date_range = (END_DATE - START_DATE).days

    for index in range(1, count + 1):

        purchase_date = START_DATE + timedelta(
            days=rng.randint(0, date_range)
        )

        status = rng.choices(
            ["completed", "cancelled", "pending"],
            weights=[85, 10, 5],
            k=1,
        )[0]

        invoices.append(
            (
                rng.choice(customer_ids),
                f"INV-{index:08d}",
                purchase_date,
                status,
            )
        )

    return invoices


def generate_invoice_items(
    invoice_ids: list[int],
    products: list[tuple],
    rng: random.Random,
) -> list[tuple]:

    items = []

    for invoice_id in invoice_ids:

        item_count = rng.randint(
            1, min(5, len(products))
        )

        selected_products = rng.sample(
            products,
            k=item_count,
        )

        for product_id, price in selected_products:

            items.append(
                (
                    invoice_id,
                    product_id,
                    rng.randint(1, 3),
                    price,
                )
            )

    return items


async def insert_batches(
    cursor: psycopg.AsyncCursor,
    query: str,
    records: list[tuple],
) -> None:

    for start in range(
        0, len(records), BATCH_SIZE
    ):

        batch = records[
            start:start + BATCH_SIZE
        ]

        await cursor.executemany(
            query,
            batch,
        )


async def seed_database(
    customer_count: int = 5000,
    product_count: int = 1000,
    invoice_count: int = 30000,
    seed: int = 42,
) -> None:

    if min(
        customer_count,
        product_count,
        invoice_count,
    ) <= 0:
        raise ValueError(
            "Record counts must be positive."
        )

    start_time = perf_counter()

    rng = random.Random(seed)

    conninfo = make_conninfo(
        host=settings.postgres_host,
        port=settings.postgres_port,
        user=settings.postgres_user,
        password=settings.postgres_password,
        dbname=settings.postgres_db,
    )

    async with await psycopg.AsyncConnection.connect(
        conninfo
    ) as conn:

        async with conn.cursor() as cursor:

            await cursor.execute(
                """
                LOCK TABLE
                    customers,
                    products,
                    invoices,
                    invoice_items
                IN SHARE ROW EXCLUSIVE MODE
                """
            )

            await cursor.execute(
                """
                SELECT
                    EXISTS (SELECT 1 FROM customers)
                    OR EXISTS (SELECT 1 FROM products)
                    OR EXISTS (SELECT 1 FROM invoices)
                    OR EXISTS (SELECT 1 FROM invoice_items)
                """
            )

            result = await cursor.fetchone()

            if result[0]:
                raise RuntimeError(
                    "Database already contains data. "
                    "Seeding aborted to prevent duplicates."
                )

            # Customers

            customers = generate_customers(
                customer_count,
                seed,
                rng,
            )

            await insert_batches(
                cursor,
                """
                INSERT INTO customers (
                    name, email, city, state
                )
                VALUES (%s, %s, %s, %s)
                """,
                customers,
            )

            await cursor.execute(
                "SELECT id FROM customers ORDER BY id"
            )

            customer_ids = [
                row[0]
                for row in await cursor.fetchall()
            ]

            logger.info(
                "Customers inserted: %d",
                len(customer_ids),
            )

            # Products

            generator = ProductGenerator(seed=seed)

            generated_products = generator.generate(
                count=product_count
            )

            product_records = [
                (
                    item["name"],
                    item["description"],
                    item["category"],
                    item["price"],
                )
                for item in generated_products
            ]

            await insert_batches(
                cursor,
                """
                INSERT INTO products (
                    name, description, category, price
                )
                VALUES (%s, %s, %s, %s)
                """,
                product_records,
            )

            await cursor.execute(
                """
                SELECT id, price
                FROM products
                ORDER BY id
                """
            )

            products = await cursor.fetchall()

            logger.info(
                "Products inserted: %d",
                len(products),
            )

            # Invoices

            invoices = generate_invoices(
                invoice_count,
                customer_ids,
                rng,
            )

            await insert_batches(
                cursor,
                """
                INSERT INTO invoices (
                    customer_id,
                    invoice_number,
                    purchase_date,
                    status
                )
                VALUES (%s, %s, %s, %s)
                """,
                invoices,
            )

            await cursor.execute(
                "SELECT id FROM invoices ORDER BY id"
            )

            invoice_ids = [
                row[0]
                for row in await cursor.fetchall()
            ]

            logger.info(
                "Invoices inserted: %d",
                len(invoice_ids),
            )

            # Invoice items

            invoice_items = generate_invoice_items(
                invoice_ids,
                products,
                rng,
            )

            await insert_batches(
                cursor,
                """
                INSERT INTO invoice_items (
                    invoice_id,
                    product_id,
                    quantity,
                    unit_price
                )
                VALUES (%s, %s, %s, %s)
                """,
                invoice_items,
            )

            logger.info(
                "Invoice items inserted: %d",
                len(invoice_items),
            )

        await conn.commit()

    elapsed_time = perf_counter() - start_time

    logger.info("Database seeding completed.")
    logger.info(
        "Total execution time: %.2f seconds",
        elapsed_time,
    )


def main() -> None:

    parser = argparse.ArgumentParser(
        description="Generate synthetic ecommerce data."
    )

    parser.add_argument(
        "--customers", type=int, default=5000
    )

    parser.add_argument(
        "--products", type=int, default=1000
    )

    parser.add_argument(
        "--invoices", type=int, default=30000
    )

    parser.add_argument(
        "--seed", type=int, default=42
    )

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    asyncio.run(
        seed_database(
            customer_count=args.customers,
            product_count=args.products,
            invoice_count=args.invoices,
            seed=args.seed,
        )
    )


if __name__ == "__main__":
    main()
