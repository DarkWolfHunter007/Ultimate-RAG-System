import unittest
from unittest.mock import Mock
from ingestion.vector_indexer import VectorIndexer


class ParentLimitTests(unittest.TestCase):
    def test_parent_does_not_displace_searchable_rows(self):
        index = VectorIndexer.__new__(VectorIndexer)
        index.collection = Mock()
        index.collection.count.return_value = 4

        def ranked(n_results, **kwargs):
            return {k: [v[:n_results]] for k, v in {
                "ids": ["p", "a", "b", "c"], "documents": ["parent", "one", "two", "three"],
                "distances": [0, .1, .2, .3],
                "metadatas": [{"chunk_type":"parent"}, {"source":"legacy"}, {}, {}]
            }.items()}

        index.collection.query.side_effect = ranked
        hits = index.search_vector("", top_k=2, query_embedding=[1.0])
        self.assertEqual([hit["chunk_id"] for hit in hits], ["a", "b"])
