from sqlalchemy import create_engine, Column, Integer, String, ForeignKey
from sqlalchemy.orm import sessionmaker, relationship, declarative_base
import numpy as np

from config import settings

Base = declarative_base()
engine = create_engine(settings.DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)

class Person(Base):
    __tablename__ = "persons"
    id = Column(Integer, primary_key=True, index=True)
    name = Column(String, index=True, nullable=False)
    embeddings = relationship("FaceEmbedding", back_populates="person")

class FaceEmbedding(Base):
    __tablename__ = "face_embeddings"
    id = Column(Integer, primary_key=True, index=True)
    person_id = Column(Integer, ForeignKey("persons.id"))
    embedding = Column(String, nullable=False)  

    person = relationship("Person", back_populates="embeddings")

    def set_embedding(self, emb):
        if isinstance(emb, np.ndarray):
            emb = emb.tolist()
        self.embedding = ",".join(map(str, emb))

    def get_embedding(self) -> np.ndarray:
        return np.fromstring(self.embedding, sep=",", dtype="float32")

def init_db():
    Base.metadata.create_all(bind=engine)
