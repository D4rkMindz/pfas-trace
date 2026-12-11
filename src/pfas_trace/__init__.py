import argparse
import sys


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="pfas-trace")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("predict", help="score pfas_features with the champion and write pfas_predictions")
    p.add_argument("--watch", action="store_true", help="loop every PREDICTOR_POLL_SECONDS")
    c = sub.add_parser("serving-check", help="compare serving predictions with a run's logged test predictions")
    c.add_argument("run_id")
    r = sub.add_parser("promote", help="serving-check a run, register its model and set the champion alias")
    r.add_argument("run_id")
    a = sub.add_parser("api", help="run the API server")
    a.add_argument("--host", default="0.0.0.0")
    a.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)
    from pfas_trace.config import setup_logging  # lazy: --help works without a .env
    setup_logging()

    if args.command == "predict":
        from pfas_trace import predict
        predict.watch() if args.watch else predict.predict_once()
    elif args.command == "serving-check":
        from pfas_trace import predict
        diff = predict.serving_check(args.run_id)
        print(f"max abs difference: {diff:.3e}")
        if diff >= predict.SERVING_TOLERANCE:
            sys.exit(1)
    elif args.command == "promote":
        from pfas_trace import predict
        from pfas_trace.config import settings
        version = predict.promote(args.run_id, settings.MLFLOW_MODEL_NAME, settings.MLFLOW_MODEL_ALIAS)
        print(f"{settings.MLFLOW_MODEL_NAME} version {version} is now '{settings.MLFLOW_MODEL_ALIAS}'")
    else:
        import uvicorn
        uvicorn.run("pfas_trace.api.app:app", host=args.host, port=args.port)
