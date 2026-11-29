from practice.models import VerificationTask
from practice.database import SessionLocal
from datetime import datetime
# task_id 
# output is : {"task_id": 101, "status": "pending"}
# input is: text
# status : pending 

def insert_task_id(text:str):
    with SessionLocal() as session:

        task = VerificationTask(original_text=text,status="pending",created_at=datetime.now())
        session.add(task)
        session.commit()
        session.refresh(task)
        
        # get the id and status, and return the id and status

        return {
            "task_id": task.task_id,
            "status": task.status
        }
    
    
    
    
        
        
    
    
    
    