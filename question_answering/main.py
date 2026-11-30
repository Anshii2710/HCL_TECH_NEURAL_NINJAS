import argparse
import json
import logging
import sys
from qa.pipeline import ingest, hybrid_retrieve, reranked_retrieve

def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Annual report hybrid retrieval")
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("ingest")
    build.add_argument("--manifest", required=True)
    search = sub.add_parser("search")
    search.add_argument("query")
    search.add_argument("--top-k", type=int, default=10)
    search.add_argument("--company")
    search.add_argument("--year")
    search.add_argument("--rerank", action="store_true", help="Apply a cross encoder after RRF")
    search.add_argument("--rerank-candidates", type=int, default=30)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    if args.command == "ingest": print(f"Indexed {ingest(args.manifest)} chunks")
    else:
        filters = dict(company_name=args.company, fiscal_year=args.year)
        result = (reranked_retrieve(args.query, args.top_k, rerank_candidates=args.rerank_candidates, **filters)
                  if args.rerank else hybrid_retrieve(args.query, args.top_k, **filters))
        print(json.dumps(result, ensure_ascii=False, indent=2))

if __name__ == "__main__": main()
