from starlette.concurrency import run_in_threadpool
from starlette._utils import is_async_callable


class BackgroundTask:

    def __init__(self, func, *args, **kwargs):
        self.func = func
        self.args = args
        self.kwargs = kwargs
        self.is_async = is_async_callable(func)

    async def __call__(self):

        if self.is_async:
            await self.func(*self.args, **self.kwargs)

        else:
            await run_in_threadpool(
                self.func,
                *self.args,
                **self.kwargs
            )