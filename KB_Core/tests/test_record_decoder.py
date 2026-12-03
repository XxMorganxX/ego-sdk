from kb_core.connectors import PushDecoder, RecordDecoder


def test_decoder_satisfies_protocol():
    assert isinstance(RecordDecoder(), PushDecoder)


def test_decode_maps_payload_to_record():
    rec = RecordDecoder().decode({
        "external_id": "evt-1", "title": "Hello World",
        "content": "  body  ", "parent_path": "Inbox", "tags": ["x"],
    })
    assert rec.source == "webhook" and rec.external_id == "evt-1"
    assert rec.type == "note" and rec.content == "body"
    assert rec.parent_path == "Inbox" and rec.slug == "Hello_World"
    assert rec.tags == ["x"]


def test_decode_content_falls_back_to_title_then_id():
    assert RecordDecoder().decode({"external_id": "e"}).content == "e"
    assert RecordDecoder().decode({"external_id": "e", "title": "T"}).content == "T"


def test_a_decoder_built_by_hand_can_be_given_another_name():
    decoder = RecordDecoder()
    decoder.source = "orders"
    assert decoder.decode({"external_id": "o1"}).source == "orders"
    assert RecordDecoder.source == "webhook"            # the class default is untouched
