"""Read-only diagnosis of Wikontic's Russian ontology search indexes.

Run in the same Python environment as the initializer. No models are loaded,
no embeddings are generated, and no collections or indexes are modified.
"""
import argparse
import json


def inspect_database(client, database_name, probe=True):
    db = client[database_name]
    report = {"database": database_name, "ping": client.admin.command("ping").get("ok"), "collections": []}
    report["mongodb_version"] = client.admin.command("buildInfo").get("version")
    for name in ["entity_type_aliases", "property_aliases"]:
        collection = db[name]
        entry = {"name": name, "documents_estimate": collection.estimated_document_count()}
        report["collections"].append(entry)
        sample = collection.find_one({"alias_text_embedding": {"$type": "array"}}, {"alias_text_embedding": 1})
        vector = sample.get("alias_text_embedding") if sample else None
        entry["sample_embedding_dimensions"] = len(vector) if vector else None
        try:
            indexes = list(collection.list_search_indexes())
        except Exception as exc:
            entry["index_listing_error"] = str(exc)
            continue
        entry["indexes"] = []
        for index in indexes:
            details = {key: index.get(key) for key in ["name", "type", "status", "queryable", "statusDetail", "latestDefinition"]}
            entry["indexes"].append(details)
            if not probe or not vector or not index.get("name"):
                continue
            try:
                # Probe the actual operation used by Wikontic, with an existing vector.
                # This distinguishes readiness-metadata problems from unusable search.
                results = list(collection.aggregate([
                    {"$vectorSearch": {"index": index["name"], "path": "alias_text_embedding",
                                       "queryVector": vector, "numCandidates": 10, "limit": 1}},
                    {"$project": {"_id": 0, "score": {"$meta": "vectorSearchScore"}}},
                ], maxTimeMS=15000))
                details["vector_search_probe"] = {"succeeded": True, "matches": len(results)}
            except Exception as exc:
                details["vector_search_probe"] = {"succeeded": False, "error": str(exc)}
    return report


def main():
    from pymongo import MongoClient
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mongo-uri", default="mongodb://localhost:27018/?directConnection=true")
    parser.add_argument("--database", default="wikidata_ontology_ru")
    parser.add_argument("--no-probe", action="store_true", help="Only inspect metadata; skip read-only vector queries")
    args = parser.parse_args()
    with MongoClient(args.mongo_uri, serverSelectionTimeoutMS=10000, connectTimeoutMS=10000, socketTimeoutMS=20000) as client:
        report = inspect_database(client, args.database, probe=not args.no_probe)
    print(json.dumps(report, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
