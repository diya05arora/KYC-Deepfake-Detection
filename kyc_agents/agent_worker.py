
import json
import sys
import traceback


def main():
    agent_name = sys.argv[1]
    video_path = sys.argv[2]
    csv_path = sys.argv[3] or None
    video_id = sys.argv[4] or None

    if agent_name == "visual":
        from visual import VisualAgent
        agent = VisualAgent()
        agent.load()
        result = agent.analyze(video_path, video_id=video_id)

    elif agent_name == "rppg":
        from rppg import RPPGAgent
        agent = RPPGAgent()
        agent.load()
        result = agent.analyze(video_path, video_id=video_id)

    elif agent_name == "capture_integrity":
        from capture_integrity import TimingAgent
        agent = TimingAgent()
        agent.load()
        result = agent.analyze(
            video_path,
            video_id=video_id,
            metadata_csv=csv_path
        )

    else:
        raise ValueError(f"Unknown agent: {agent_name}")

    print("__AGENT_RESULT__" + json.dumps(
        result, default=str, allow_nan=False
    ))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("__AGENT_ERROR__" + json.dumps({
            "error": f"{type(exc).__name__}: {str(exc)}",
            "traceback": traceback.format_exc()
        }))
        sys.exit(1)
