from sqlalchemy import CheckConstraint, Integer, String, Text

from spend_mind.models import Base, ProductType


def test_product_type_table_is_registered_in_base_metadata() -> None:
    assert Base.metadata.tables["product_types"] is ProductType.__table__


def test_product_type_columns_and_constraints() -> None:
    table = ProductType.__table__

    assert type(table.c.id.type) is Integer
    assert not table.c.id.nullable
    assert table.primary_key.name == "pk_product_types"
    assert list(table.primary_key.columns.keys()) == ["id"]

    assert isinstance(table.c.name.type, String)
    assert table.c.name.type.length == 100
    assert not table.c.name.nullable
    normalized = table.c.normalized_name
    assert isinstance(normalized.type, Text)
    assert normalized.type.collation == "C"
    assert not normalized.nullable
    assert normalized.computed.persisted is True
    assert str(normalized.computed.sqltext) == "normalize_product_name(name)"

    (index,) = table.indexes
    assert index.name == "uq_product_types_normalized_name"
    assert index.unique
    assert list(index.expressions) == [normalized]
    (check,) = (
        constraint
        for constraint in table.constraints
        if isinstance(constraint, CheckConstraint)
    )
    assert check.name == "ck_product_types_normalized_name_nonempty"
    assert str(check.sqltext) == "normalize_product_name(name) <> ''"
