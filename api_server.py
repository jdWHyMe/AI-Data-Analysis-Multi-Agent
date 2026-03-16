from fastapi import FastAPI
from api.routes import router

#intialize the app 
app = FastAPI(
    title="Agent API",
    description="API for using/ calling AI agent for different functions",
    version="1.0.0"
)

app.include_router(router)