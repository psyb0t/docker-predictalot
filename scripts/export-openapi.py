"""Export the public REST contract without starting the service."""

import json
import tomllib
from pathlib import Path

from predictalot.server import app

PROJECT_FILE = Path(__file__).resolve().parents[1] / "pyproject.toml"
BEARER = "BearerAuth"
LEGACY_AUTH_PARAMETERS = {"authorization", "apiToken"}
HEALTH_PATH = "/healthz"
TAG_LABELS = {
    "meta": "Health",
    "models": "Foundation model lifecycle",
    "univariate": "Univariate forecasts",
    "multivariate": "Multivariate forecasts",
    "ohlcv": "OHLCV forecasts",
    "covariates-past": "Forecasts with past covariates",
    "covariates-future": "Forecasts with future covariates",
    "covariates": "Forecasts with past and future covariates",
    "samples": "Sample paths",
    "tabular": "Tabular models",
    "tabular-meta": "Tabular meta-learners",
}
OPERATION_DESCRIPTIONS = {
    "list_backends": "List the available training backends and supported prediction modes.",
    "train": "Train a supervised model on the supplied history and save it by model ID.",
    "delete_model": "Delete the saved tabular model with the specified model ID.",
    "forecast_batch": "Forecast a batch of candlestick series with shared model settings.",
    "unload_models": "Release idle foundation-model weights and runtime caches.",
    "train_calibrated": "Fit a direction model and calibrate probabilities on a held-out tail.",
    "forecast_calibrated": "Return calibrated direction probabilities from a saved tabular model.",
    "train_stacking": "Train base learners and a stacking learner using time-ordered folds.",
    "forecast_stacking": "Return the stacked prediction from a saved tabular model.",
    "train_diversified": "Select models using time-ordered validation and residual correlation.",
    "forecast_diversified": "Combine predictions from the members of a saved diversified ensemble.",
}
REQUEST_EXAMPLES = {
    "forecast_univariate": {
        "model": "chronos-2",
        "context": [[10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]],
        "config": {"horizon": 5},
    },
    "forecast_ohlcv": {
        "model": "kronos-base",
        "context": [
            {"time": "2000-01-03T08:00:00Z", "open": 100, "high": 105, "low": 99, "close": 104},
            {"time": "2000-01-03T08:05:00Z", "open": 104, "high": 106, "low": 101, "close": 103},
        ],
        "futureTimestamps": ["2000-01-03T08:10:00Z"],
        "config": {"contextLength": 128, "extra": {"topK": 1, "topP": 1}},
    },
}


_single_example = REQUEST_EXAMPLES["forecast_ohlcv"]
REQUEST_EXAMPLES["forecast_batch_ohlcv"] = {
    "model": _single_example["model"],
    "config": _single_example["config"],
    "series": [
        {
            "context": _single_example["context"],
            "futureTimestamps": _single_example["futureTimestamps"],
        },
        {
            "context": [
                {"time": "2000-01-03T08:00:00Z", "open": 20, "high": 22, "low": 19, "close": 21},
                {"time": "2000-01-03T08:05:00Z", "open": 21, "high": 24, "low": 20, "close": 23},
            ],
            "futureTimestamps": _single_example["futureTimestamps"],
        },
    ],
}


def add_curl_example(method: str, route: str, operation: dict) -> None:
    path = route.replace("{model_id}", "demo-model")
    lines = [f'curl --fail-with-body -X {method.upper()} "$PREDICTALOT_URL{path}"']
    if operation.get("security"):
        lines.append('  -H "Authorization: Bearer $PREDICTALOT_AUTH_TOKENS"')
    if request := operation.get("requestBody"):
        lines.append("  -H 'Content-Type: application/json'")
        if example := REQUEST_EXAMPLES.get(operation["operationId"]):
            request["content"]["application/json"]["example"] = example
            lines.append(f"  --data '{json.dumps(example, indent=2)}'")
        else:
            lines.append("  --data-binary @request.json")
    shell_continuation = " " + chr(92) + "\n"
    operation["x-codeSamples"] = [
        {"lang": "curl", "label": "curl", "source": shell_continuation.join(lines)},
    ]


def main() -> None:
    schema = app.openapi()
    project = tomllib.loads(PROJECT_FILE.read_text(encoding="utf-8"))["project"]
    schema["info"]["version"] = project["version"]
    schema["info"]["description"] = (
        "Run zero-shot time-series forecasts and train or serve tabular models over REST. "
        "Deploy Predictalot and use its base URL for requests."
    )
    schema["servers"] = [{"url": "http://127.0.0.1:8080", "description": "Local server"}]
    schema["tags"] = [{"name": tag, "description": label} for tag, label in TAG_LABELS.items()]
    schema["components"]["schemas"]["RequestError"] = {
        "type": "object",
        "required": ["detail"],
        "properties": {"detail": {"type": "string"}},
    }
    schema["components"]["securitySchemes"] = {
        BEARER: {"type": "http", "scheme": "bearer"},
    }

    for route, operations in schema["paths"].items():
        for method, operation in operations.items():
            if route == HEALTH_PATH:
                operation["operationId"] = "health"
                operation["summary"] = "Check server health"
                operation["description"] = "Check whether the REST server is accepting requests."
                add_curl_example(method, route, operation)
                continue
            tag = operation["tags"][0].replace("-", "_")
            name = operation["operationId"].split("_v1_", 1)[0].removeprefix("post_")
            operation["operationId"] = f"{name}_{tag}"
            group = TAG_LABELS[tag.replace("_", "-")]
            action = name.replace("_", " ").capitalize()
            operation["summary"] = f"{action} ({group})"
            description = {
                "forecast": f"Use one foundation model to generate {group.lower()}.",
                "ensemble": f"Combine results from multiple foundation models for {group.lower()}.",
                "list_models": f"List models for {group.lower()} with their current load state.",
            }.get(name, OPERATION_DESCRIPTIONS.get(name))
            if tag == "tabular":
                description = {
                    "forecast": "Predict value, direction, or quantiles with a saved model.",
                    "ensemble": "Combine predictions from several saved tabular models.",
                    "list_models": "List saved models and their training and prediction metadata.",
                }.get(name, description)
            elif tag == "ohlcv" and name == "forecast":
                description = "Use Kronos Base to forecast candles at the requested timestamps."
            operation["description"] = description or operation.get(
                "description", operation["summary"]
            )
            # The bearer scheme represents auth in clients. The compatibility
            # query parameter stays documented in the authored REST guide.
            parameters = [
                parameter
                for parameter in operation.pop("parameters", [])
                if parameter["name"] not in LEGACY_AUTH_PARAMETERS
            ]
            if parameters:
                operation["parameters"] = parameters
            operation["security"] = [{BEARER: []}]
            error_statuses = {"401": "Missing or invalid bearer token"}
            if "requestBody" in operation:
                error_statuses["413"] = "Request body exceeds the configured size limit"
            for status, description in error_statuses.items():
                operation["responses"][status] = {
                    "description": description,
                    "content": {
                        "application/json": {
                            "schema": {"$ref": "#/components/schemas/RequestError"},
                        },
                    },
                }
            add_curl_example(method, route, operation)

    print(json.dumps(schema, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
