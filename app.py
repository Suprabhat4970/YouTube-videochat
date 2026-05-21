from dotenv import load_dotenv
load_dotenv()
from rag_pipeline import YouTubeRAG

def main():
    rag = YouTubeRAG()

    video_id = input("Enter YouTube Video ID: ")

    print("\nLoading transcript...")
    text = rag.load_transcript(video_id)

    print("Building vector index...")
    rag.build_index(text)

    print("\nAsk questions (type exit to stop)\n")

    while True:
        q = input("You: ")
        if q.lower() == "exit":
            break

        answer = rag.ask(q)
        print("\nAI:", answer, "\n")


if __name__ == "__main__":
    main()