
import asyncio
import json

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse

from master_engine import MasterAudioEngine


app = FastAPI()

engine = MasterAudioEngine()
engine.start()


@app.get("/")
def get_dashboard():
    with open("../dashboard/index.html", "r") as f:
        return HTMLResponse(content=f.read())


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()

    async def send_telemetry():
        try:
            while True:
                data = {}

                try:
                    while not engine.telemetry_queue.empty():
                        data.update(
                            engine.telemetry_queue.get_nowait()
                        )
                except Exception:
                    pass

                plot_b64 = engine.eq.generate_response_plot(
                    bass_db=engine.params["bass_db"],
                    mid_db=engine.params["mid_db"],
                    treble_db=engine.params["treble_db"],
                )

                data["plot"] = plot_b64

                await websocket.send_text(json.dumps(data))
                await asyncio.sleep(0.15)

        except WebSocketDisconnect:
            pass

    telemetry_task = asyncio.create_task(send_telemetry())

    try:
        while True:
            msg = await websocket.receive_text()
            control_params = json.loads(msg)
            engine.update_params(control_params)

    except WebSocketDisconnect:
        telemetry_task.cancel()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
