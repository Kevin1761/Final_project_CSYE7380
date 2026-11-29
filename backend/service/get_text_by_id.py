from sqlalchemy.util.cython import returns

from backend.vo.obj import result
from practice.database import SessionLocal
from practice.models import VerificationTask

def get_text_by_id(id:int):
    with SessionLocal() as session:
        object=session.get(VerificationTask, id)
        if (object == None):
            return "no object"
        result =object.original_text

    return result

if __name__=="__main__":
    result=get_text_by_id(2)
    print(result)