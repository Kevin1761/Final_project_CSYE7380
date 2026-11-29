from practice.database import SessionLocal
from practice.models import VerificationTask
def update_task_status(task_id:int):
    with SessionLocal() as session:
        object = session.get(VerificationTask,task_id)
        if object is not None:
            object.status="completed"
            session.commit()

if __name__=="__main__":
    update_task_status(1)