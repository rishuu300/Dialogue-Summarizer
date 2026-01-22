import tensorflow as tf
from transformers import TFAutoModelForSeq2SeqLM
from src.preprocessing import preprocess
from src.config import MODEL_NAME
from src.logger import logger


logger.info("Loading model and data.")

model = TFAutoModelForSeq2SeqLM.from_pretrained(
    MODEL_NAME,
    from_pt=True
)

data = preprocess()

# Converting the data suitable for tensorflow
tf_train = model.prepare_tf_dataset(
    data["train"],
    shuffle=True,
    batch_size=2
)

tf_val = model.prepare_tf_dataset(
    data["validation"],
    shuffle=False,
    batch_size=2
)

logger.info("Loaded model and data.")

logger.info("Loading optimizer.")
optimizer = tf.keras.optimizers.Adam(learning_rate=2e-5)

logger.info("Compiling the model.")
model.compile(optimizer=optimizer)

logger.info("Fitting the model.")
model.fit(
    tf_train,
    validation_data=tf_val,
    epochs=1
)

logger.info("Saving the model.")
model.save_pretrained("./tf_finetuned_model")