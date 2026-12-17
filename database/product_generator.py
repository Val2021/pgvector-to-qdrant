import json
import random

from decimal import Decimal
from itertools import product
from pathlib import Path
from typing import Any


TEMPLATES_PATH = Path(__file__).with_name(
    "product_templates.json"
)

BRANDS = [
    "NorthPeak",
    "NovaCore",
    "Everline",
    "BrightStone",
    "Vertex",
    "BlueRiver",
    "SilverOak",
    "UrbanEdge",
    "ClearWave",
    "Summit",
]


class ProductGenerator:

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed
        self.templates = self._load_templates()

    @staticmethod
    def _load_templates() -> list[dict[str, Any]]:
        with TEMPLATES_PATH.open(
            encoding="utf-8"
        ) as file:
            return json.load(file)

    def generate(
        self,
        count: int = 1000,
    ) -> list[dict[str, Any]]:

        if count <= 0:
            raise ValueError(
                "Product count must be positive."
            )

        rng = random.Random(self.seed)

        combinations = []

        for template in self.templates:

            variants = list(
                product(
                    template["specifications"],
                    template["features"],
                    template["use_cases"],
                )
            )

            rng.shuffle(variants)

            combinations.append(
                (template, variants)
            )

        max_products = sum(
            len(variants)
            for _, variants in combinations
        )

        if count > max_products:
            raise ValueError(
                f"Requested {count} products, "
                f"but only {max_products} unique "
                "combinations are available."
            )

        products = []

        while len(products) < count:

            for template, variants in combinations:

                if not variants:
                    continue

                specification, feature, use_case = (
                    variants.pop()
                )

                product_number = len(products) + 1

                brand = rng.choice(BRANDS)

                model = f"{product_number:05d}"

                name = (
                    f"{brand} "
                    f"{template['product_type']} "
                    f"{model}"
                )

                description = (
                    f"{template['product_type']} "
                    f"with {specification}. "
                    f"Features {feature}. "
                    f"Designed for {use_case}."
                )

                min_price, max_price = (
                    template["price_range"]
                )

                price = Decimal(
                    rng.randint(
                        min_price * 100,
                        max_price * 100,
                    )
                ) / Decimal("100")

                products.append(
                    {
                        "name": name,
                        "description": description,
                        "category": template["category"],
                        "price": price.quantize(
                            Decimal("0.01")
                        ),
                    }
                )

                if len(products) == count:
                    break

        return products
