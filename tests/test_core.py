import unittest
from src.common import bio_to_json, valid_bio_sequence, sentence_key
from src.scorer import parse_prediction, score_predictions

class CoreTests(unittest.TestCase):
    def test_bio(self):
        self.assertEqual(bio_to_json(["विराट","कोहली","दिल्ली","गए"], ["B-PER","I-PER","B-LOC","O"]),
            {"entities":[{"text":"विराट कोहली","type":"PER"},{"text":"दिल्ली","type":"LOC"}]})
        self.assertFalse(valid_bio_sequence(["O","I-PER"]))
        self.assertFalse(valid_bio_sequence(["B-ORG","I-LOC"]))
        self.assertEqual(bio_to_json([],[]),{"entities":[]})
        with self.assertRaises(ValueError):
            bio_to_json(["दिल्ली"],[])
    def test_hash(self):
        self.assertEqual(sentence_key(["भारत","में"]), sentence_key(["भारतमें"]))
        self.assertNotEqual(sentence_key(["भारत"]), sentence_key(["नेपाल"]))
    def test_schema(self):
        self.assertIsNone(parse_prediction('{"entities":[],"entities":[]}'))
        self.assertIsNone(parse_prediction('{"entities":[{"text":"दिल्ली","type":"CITY"}]}'))
        self.assertIsNone(parse_prediction('prefix {"entities":[]}'))
        self.assertEqual(parse_prediction('{"entities":[]}'), {"entities":[]})
    def test_multiset(self):
        data=[{"gold":{"entities":[{"text":"दिल्ली","type":"LOC"}]}}]
        result=score_predictions(data,['{"entities":[{"text":"दिल्ली","type":"LOC"},{"text":"दिल्ली","type":"LOC"}]}'])
        self.assertEqual(result["metrics"]["overall"]["TP"],1)
        self.assertEqual(result["metrics"]["overall"]["FP"],1)
        self.assertEqual(result["metrics"]["overall"]["FN"],0)
        result=score_predictions(data,["invalid"])
        self.assertEqual(result["invalid_json_count"],1)
        self.assertEqual(result["metrics"]["overall"]["FN"],1)

if __name__ == "__main__":
    unittest.main()
