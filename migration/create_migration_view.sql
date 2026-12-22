CREATE OR REPLACE VIEW products_migration_view AS
SELECT
    id,
    name,
    description,
    category,
    price::DOUBLE PRECISION AS price,
    embedding
FROM products;
