# -*- coding: utf-8 -*-

from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain, SequentialChain
from langchain_community.llms import Ollama

llm = Ollama(model="llama3")

idea_prompt = PromptTemplate(
    input_variables=["topic_area"],
    template="""
Ты — генератор идей для блогов. Сгенерируй интересную тему блог-поста 
в области: "{topic_area}". Дай только одну тему.
"""
)

blog_prompt = PromptTemplate(
    # Обновлено: добавлен "tone" в input_variables
    input_variables=["blog_idea", "tone"],
    template="""
Используя эту тему: "{blog_idea}",
напиши блог-пост длиной 200–300 слов. 
Соблюдай следующий тон и стиль: **{tone}**.
Пост должен быть информативным, структурированным и лёгким для чтения.
"""
)

social_prompt = PromptTemplate(
    input_variables=["full_blog_post"],
    template="""
Создай короткий пост для социальных сетей на основе этого текста:
"{full_blog_post}"

Ограничение: не более 280 символов. Делай стиль привлекательным.
"""
)

idea_chain = LLMChain(llm=llm, prompt=idea_prompt, output_key="blog_idea")
blog_chain = LLMChain(llm=llm, prompt=blog_prompt, output_key="full_blog_post")
social_chain = LLMChain(llm=llm, prompt=social_prompt, output_key="social_post")

full_chain = SequentialChain(
    chains=[idea_chain, blog_chain, social_chain],
    input_variables=["topic_area", "tone"],
    output_variables=["blog_idea", "full_blog_post", "social_post"],
    verbose=True
)

if __name__ == "__main__":
    user_input_area = input("Введите любую область интересов: ")
    user_input_tone = input("Введите желаемый тон ('формальный', 'юмористический', 'мотивационный' или любой другой): ")

    print("\n--- Запускаем генерацию контента... ---")
    results = full_chain({
        "topic_area": user_input_area,
        "tone": user_input_tone
    })
    print("--- Генерация завершена. ---")

    print("\n=== СГЕНЕРИРОВАННАЯ ТЕМА ===")
    print(results["blog_idea"])

    print("\n=== БЛОГ-ПОСТ ===")
    print(results["full_blog_post"])

    print("\n=== ПОСТ ДЛЯ СОЦСЕТЕЙ ===")
    print(results["social_post"])

    output_filename = "results.txt"
    with open(output_filename, "w", encoding="utf-8") as f:
        f.write(f"Область интересов: {user_input_area}\n")
        f.write(f"Желаемый тон: {user_input_tone}\n")
        f.write("-" * 30 + "\n")
        f.write("ТЕМА:\n")
        f.write(results["blog_idea"] + "\n\n")
        f.write("БЛОГ-ПОСТ:\n")
        f.write(results["full_blog_post"] + "\n\n")
        f.write("ПОСТ ДЛЯ СОЦСЕТЕЙ:\n")
        f.write(results["social_post"] + "\n")

    print(f"\n✅ Результаты сохранены в файл: **{output_filename}**")