from werkflow.identifiers import appears, check, extract


def test_extract_codes_versions_and_numeric_errors():
    ids = extract("Getting SQL0805N and AMQ9208E after upgrade to Streams 4.1.1.2 (APAR IT18432), error 1152")
    assert {"SQL0805N", "AMQ9208E", "IT18432", "1152"} <= ids.codes
    assert ids.versions == {"4.1.1.2"}


def test_product_names_are_not_codes():
    ids = extract("DB2 on Win10 with Java8 and x64 build")
    assert not ids.codes


def test_version_with_v_prefix_and_sentence_end():
    assert extract("Running V7.0.0.3.").versions == {"7.0.0.3"}
    assert extract("Portal 8.5 issue").versions == {"8.5"}


def test_appears_respects_boundaries():
    assert appears("4.1.1.1", "fixed in 4.1.1.1 and later")
    assert appears("4.1.1.1", "version 4.1.1.1.")
    assert not appears("4.1.1.1", "fixed in 4.1.1.10")
    assert not appears("4.1.1", "fixed in 4.1.1.10")
    assert appears("sql0805n", "Message SQL0805N appears")
    assert not appears("SQL0805N", "SQL0805NX")


def test_check_modes():
    ids = extract("Error AMQ9208E on MQ 8.0.0.4")
    docs = ["AMQ9208E: error on receive from host", "Fix pack 8.0.0.5 notes"]
    assert check(ids, docs, "codes")
    assert not check(ids, docs, "versions")
    assert check(ids, docs, "any")
    assert not check(ids, docs, "both")
    assert check(extract("How do I configure SSL?"), [], "both")  # no identifiers: no constraint
