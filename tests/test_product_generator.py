from collections import Counter

from database.product_generator import ProductGenerator


def main() -> None:

    generator = ProductGenerator(seed=42)

    products = generator.generate(count=1000)

    categories = Counter(
        item["category"] for item in products
    )

    unique_names = {
        item["name"] for item in products
    }

    unique_descriptions = {
        item["description"] for item in products
    }

    assert len(products) == 1000

    assert len(unique_names) == 1000

    assert len(unique_descriptions) == 1000

    assert len(categories) == 20

    assert all(
        count == 50
        for count in categories.values()
    )

    assert products == ProductGenerator(
        seed=42
    ).generate(count=1000)

    print(f"Total products: {len(products)}")

    print(f"Unique names: {len(unique_names)}")

    print(
        f"Unique descriptions: "
        f"{len(unique_descriptions)}"
    )

    print(f"Total categories: {len(categories)}")

    print("\nCategory distribution:")

    for category, count in sorted(
        categories.items()
    ):
        print(f"  {category}: {count}")

    print("\nSample products:")

    for item in products[:5]:

        print(f"\nName: {item['name']}")
        print(f"Category: {item['category']}")
        print(f"Description: {item['description']}")
        print(f"Price: ${item['price']}")

    print("\nAll validations passed.")


if __name__ == "__main__":
    main()
