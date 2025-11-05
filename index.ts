import * as fs from "fs";
import { ChromaClient, type Collection, type EmbeddingFunction } from "chromadb";

// Загрузка твоих данных, мудила
const parsedData = JSON.parse(fs.readFileSync("spa_parsed_data.json", "utf8"));

// Кастомная BGE-M3 Embedding функция для Chroma
class BGEM3EmbeddingFunction implements EmbeddingFunction {
  private baseUrl: string;
  private model: string;

  constructor(baseUrl: string = "http://localhost:11434", model: string = "bge-m3") {
    this.baseUrl = baseUrl;
    this.model = model;
  }

  async generate(texts: string[]): Promise<number[][]> {
    const embeddings = [];
    console.log(`🧠 Получаем BGE-M3 эмбеддинги для ${texts.length} документов...`);
    
    for (let i = 0; i < texts.length; i++) {
      const text = texts[i];
      if (text) {
        embeddings.push(await this.embedText(text));
      } else {
        embeddings.push(Array.from({length: 1024}, () => 0));
      }
      if ((i + 1) % 10 === 0) {
        console.log(`   Обработано: ${i + 1}/${texts.length}`);
      }
    }
    return embeddings;
  }

  private async embedText(text: string): Promise<number[]> {
    try {
      const response = await fetch(`${this.baseUrl}/api/embeddings`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          model: this.model,
          prompt: text
        })
      });

      if (!response.ok) {
        throw new Error(`HTTP error! status: ${response.status}`);
      }

      const data = await response.json() as { embedding: number[] };
      return data.embedding;
    } catch (error) {
      console.error("Ошибка BGE-M3 эмбеддингов:", error);
      // Fallback: возвращаем нулевой вектор правильного размера для BGE-M3 (1024 размерность)
      return Array.from({length: 1024}, () => 0);
    }
  }
}

// Простая обертка для совместимости
class BGEM3Embeddings {
  private embeddingFunction: BGEM3EmbeddingFunction;

  constructor(baseUrl: string = "http://localhost:11434", model: string = "bge-m3") {
    this.embeddingFunction = new BGEM3EmbeddingFunction(baseUrl, model);
  }

  async embedText(text: string): Promise<number[]> {
    const result = await this.embeddingFunction.generate([text]);
    return result[0] || Array.from({length: 1024}, () => 0);
  }

  async embedDocuments(texts: string[]): Promise<number[][]> {
    return await this.embeddingFunction.generate(texts);
  }
}

// Профессиональная Chroma векторная база данных
class ChromaVectorDB {
  private client: ChromaClient;
  private collection: Collection | null = null;
  private embeddings: BGEM3Embeddings;
  private embeddingFunction: BGEM3EmbeddingFunction;
  private collectionName = "mirasoft_documents";

  constructor() {
    this.client = new ChromaClient({
      path: "http://localhost:8000"
    });
    this.embeddings = new BGEM3Embeddings();
    this.embeddingFunction = new BGEM3EmbeddingFunction();
  }

  // Умная инициализация коллекции в Chroma
  async initializeCollection(forceRecreate: boolean = false): Promise<boolean> {
    try {
      let collectionExists = false;
      
      // Проверяем, существует ли коллекция
      try {
        this.collection = await this.client.getCollection({
          name: this.collectionName,
          embeddingFunction: this.embeddingFunction
        });
        collectionExists = true;
        console.log("📋 Найдена существующая Chroma коллекция");
        
        // Проверяем количество документов в коллекции
        const count = await this.collection.count();
        console.log(`📊 В коллекции уже есть ${count} документов`);
        
        if (count > 0 && !forceRecreate) {
          console.log("✅ Используем существующую векторную базу данных");
          return false; // Не нужно загружать документы
        }
        
      } catch (error) {
        console.log("🔍 Коллекция не найдена, создаем новую...");
      }

      // Если нужно пересоздать или коллекция пустая
      if (forceRecreate && collectionExists) {
        try {
          await this.client.deleteCollection({ name: this.collectionName });
          console.log("🗑️  Удалена старая коллекция для пересоздания");
        } catch (error) {
          console.log("⚠️  Не удалось удалить старую коллекцию:", error);
        }
      }

      // Создаем новую коллекцию с кастомной embedding функцией
      this.collection = await this.client.createCollection({
        name: this.collectionName,
        metadata: { 
          description: "Mirasoft ERP документы с BGE-M3 эмбеддингами",
          created_at: new Date().toISOString(),
          data_source: "spa_parsed_data.json"
        },
        embeddingFunction: this.embeddingFunction
      });
      console.log("✅ Создана новая Chroma коллекция");
      return true; // Нужно загрузить документы
      
    } catch (error) {
      console.error("❌ Ошибка инициализации Chroma:", error);
      throw error;
    }
  }

  // Разбиваем текст на чанки для лучшего поиска
  private chunkText(text: string, chunkSize: number = 1000, overlap: number = 200): string[] {
    const chunks: string[] = [];
    let start = 0;
    
    while (start < text.length) {
      const end = Math.min(start + chunkSize, text.length);
      chunks.push(text.slice(start, end));
      start = end - overlap;
      
      if (start >= text.length - overlap) break;
    }
    
    return chunks;
  }

  // Загружаем документы в Chroma
  async loadDocuments(pages: any[]): Promise<void> {
    if (!this.collection) {
      throw new Error("Коллекция не инициализирована!");
    }

    console.log("📚 Загружаем документы в Chroma векторную базу...");
    
    const allDocuments: string[] = [];
    const allMetadata: any[] = [];
    const allIds: string[] = [];

    // Подготавливаем данные
    for (let i = 0; i < pages.length; i++) {
      const page = pages[i];
      const headings = page.content?.headings || [];
      const text = page.content?.text || '';
      const fullText = `${page.title}\n${headings.join('\n')}\n${text}`;
      
      // Разбиваем на чанки
      const chunks = this.chunkText(fullText);
      
      for (let j = 0; j < chunks.length; j++) {
        const chunk = chunks[j];
        if (!chunk || chunk.trim().length < 50) continue; // Пропускаем короткие чанки
        
        allDocuments.push(chunk);
        allMetadata.push({
          title: page.title || 'Без названия',
          url: page.url || '',
          headings: headings.join(", "),
          pageIndex: i,
          chunkIndex: j
        });
        allIds.push(`page_${i}_chunk_${j}`);
      }
      
      if (i % 10 === 0) {
        console.log(`   Подготовлено страниц: ${i + 1}/${pages.length}`);
      }
    }

    console.log(`📝 Подготовлено ${allDocuments.length} чанков для индексации`);

    // Добавляем в Chroma батчами для лучшей производительности
    // Chroma автоматически создаст эмбеддинги используя нашу кастомную функцию
    const batchSize = 50; // Уменьшаем batch размер для стабильности
    for (let i = 0; i < allDocuments.length; i += batchSize) {
      const endIndex = Math.min(i + batchSize, allDocuments.length);
      
      console.log(`🧠 Обрабатываем batch ${Math.floor(i/batchSize) + 1}: документы ${i + 1}-${endIndex}`);
      
      await this.collection.add({
        ids: allIds.slice(i, endIndex),
        documents: allDocuments.slice(i, endIndex),
        metadatas: allMetadata.slice(i, endIndex)
        // Убираем embeddings - Chroma создаст их автоматически
      });
      
      console.log(`   ✅ Добавлено в Chroma: ${endIndex}/${allDocuments.length} документов`);
    }
    
    console.log(`✅ Загружено ${allDocuments.length} документов в Chroma векторную базу`);
  }

  // Семантический поиск через Chroma
  async similaritySearch(query: string, k: number = 5): Promise<any[]> {
    if (!this.collection) {
      throw new Error("Коллекция не инициализирована!");
    }

    console.log(`🔍 Выполняем семантический поиск в Chroma: "${query}"`);
    
    // Ищем в Chroma используя текстовый запрос
    // Chroma автоматически создаст эмбеддинг используя нашу кастомную функцию
    const results = await this.collection.query({
      queryTexts: [query],
      nResults: k,
      include: ["documents", "metadatas", "distances"]
    });

    if (!results.documents || !results.documents[0]) {
      return [];
    }

    // Форматируем результаты
    const formattedResults = [];
    for (let i = 0; i < results.documents[0].length; i++) {
      formattedResults.push({
        content: results.documents[0][i],
        metadata: results.metadatas?.[0]?.[i],
        distance: results.distances?.[0]?.[i],
        similarity: 1 - (results.distances?.[0]?.[i] || 0) // Конвертируем distance в similarity
      });
    }

    console.log(`📊 Найдено ${formattedResults.length} релевантных документов`);
    return formattedResults;
  }
}

// Создаем профессиональную Chroma векторную базу данных (блядь!)
const chromaDB = new ChromaVectorDB();

// Функция для работы с Ollama LLM
async function callOllama(prompt: string): Promise<string> {
  try {
    const response = await fetch("http://localhost:11434/api/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        model: "mistral",
        prompt: prompt,
        stream: false,
        options: {
          temperature: 0.1,
          top_k: 40,
          top_p: 0.9
        }
      })
    });

    if (!response.ok) {
      throw new Error(`HTTP error! status: ${response.status}`);
    }

    const data = await response.json() as { response: string };
    return data.response;
  } catch (error) {
    return `Ошибка, мудак: ${error}`;
  }
}

// Умная инициализация системы (профессионально!)
async function initializeSystem(forceReload: boolean = false): Promise<void> {
  console.log("🚀 Инициализация профессиональной Chroma + BGE-M3 системы...");
  console.log("Структура данных:", Object.keys(parsedData));
  console.log("Количество страниц:", parsedData.totalPages);
  
  // Умная инициализация Chroma коллекции
  const needsLoading = await chromaDB.initializeCollection(forceReload);
  
  if (needsLoading) {
    console.log("📚 Загружаем документы в векторную базу (это может занять время)...");
    await chromaDB.loadDocuments(parsedData.pages);
    console.log("✅ Документы успешно загружены и проиндексированы!");
  } else {
    console.log("⚡ Используем существующие данные из векторной базы!");
  }
  
  console.log("✅ Профессиональная векторная база данных готова к работе!");
}

// Профессиональный RAG (Retrieval-Augmented Generation) инструмент
const professionalRAGTool = {
  name: "professional_data_analyzer",
  description: "Профессиональный анализ данных Mirasoft с использованием векторного поиска и семантического анализа",
  func: async (input: string): Promise<string> => {
    try {
      console.log(`🔍 Выполняем семантический поиск для: "${input}"`);
      
      // Семантический поиск по Chroma векторной базе (профессионально!)
      const relevantDocs = await chromaDB.similaritySearch(input, 5);
      
      if (relevantDocs.length === 0) {
        return "К сожалению, в векторной базе данных не найдено релевантной информации по вашему запросу.";
      }
      
      console.log(`📚 Найдено ${relevantDocs.length} релевантных документов`);
      
      // Составляем контекст из найденных документов
      const context = relevantDocs.map((doc: any, index: number) => `
[Документ ${index + 1}] (Similarity: ${doc.similarity?.toFixed(3) || 'N/A'})
Страница: ${doc.metadata?.title || 'Неизвестно'}
URL: ${doc.metadata?.url || 'Неизвестно'}
Заголовки: ${doc.metadata?.headings || 'Нет'}
Содержимое: ${doc.content}
---`).join("\n");

      // Профессиональный промпт для RAG
      const ragPrompt = `Ты профессиональный ИИ-аналитик ERP системы Mirasoft. 

ЗАДАЧА: Ответь на вопрос пользователя, используя ТОЛЬКО предоставленную информацию из векторной базы данных.

ВОПРОС ПОЛЬЗОВАТЕЛЯ: ${input}

РЕЛЕВАНТНАЯ ИНФОРМАЦИЯ ИЗ ВЕКТОРНОЙ БАЗЫ:
${context}

ИНСТРУКЦИИ:
1. Отвечай ТОЛЬКО на русском языке
2. Используй ТОЛЬКО информацию из предоставленного контекста
3. Будь точным, конкретным и профессиональным
4. Структурируй ответ для удобства восприятия
5. Если точной информации нет, честно об этом скажи
6. Приводи конкретные цифры и факты, если они есть
7. Указывай источник информации (название страницы)

ОТВЕТ:`;

      // Получаем ответ от Ollama с использованием RAG
      const response = await callOllama(ragPrompt);
      return response;
    } catch (error) {
      return `Ошибка в профессиональном RAG анализе: ${error}`;
    }
  }
};

// Профессиональная функция анализа с RAG
export async function professionalAnalyzeData(question: string): Promise<string> {
  // Сначала проверяем, есть ли исправление для похожего вопроса
  const correction = await findCorrection(question);
  if (correction) {
    console.log("🔧 Найдено исправление пользователя, используем улучшенный ответ");
    return correction.improved_answer;
  }
  
  // Потом проверяем, есть ли сохраненный ответ на похожий вопрос
  const savedAnswer = await findSavedAnswer(question);
  if (savedAnswer) {
    console.log("🎯 Используем сохраненный ответ из базы понравившихся ответов");
    return savedAnswer;
  }
  
  // Если нет ни исправления, ни сохраненного ответа, используем RAG
  console.log("🔍 Используем RAG поиск для нового вопроса");
  
  // Получаем ответ от RAG
  const ragAnswer = await professionalRAGTool.func(question);
  
  // Проверяем, есть ли исправление для этого конкретного типа вопроса
  // и улучшаем RAG-ответ с учетом предыдущих ошибок
  const anyCorrection = await findCorrection(question);
  if (anyCorrection) {
    console.log("⚠️ Для похожого вопроса было исправление, улучшаем ответ");
    
    // Получаем базовый RAG-ответ
    const baseAnswer = await professionalRAGTool.func(question);
    
    // Улучшенный промпт с учетом предыдущих ошибок и RAG-контекста
    const improvedPrompt = `Ты профессиональный ИИ-аналитик ERP системы Mirasoft.

ВАЖНО: Для похожего вопроса пользователь ранее корректировал ответ ИИ.

ИСХОДНЫЙ ВОПРОС: ${question}

БАЗОВЫЙ ОТВЕТ ИЗ RAG: ${baseAnswer}

ПРЕДЫДУЩИЙ ОТВЕТ ИИ: ${anyCorrection.original_answer}
УЛУЧШЕННЫЙ ОТВЕТ: ${anyCorrection.improved_answer}

ЗАДАЧА: 
1. Объедини информацию из RAG с исправлением пользователя
2. Дай полный, точный и профессиональный ответ
3. Избегай ошибок из предыдущего неверного ответа
4. Используй структурированный формат
5. Отвечай ТОЛЬКО на русском языке

ИТОГОВЫЙ ОТВЕТ:`;
    
    return await callOllama(improvedPrompt);
  }
  
  return ragAnswer;
}

// Флаг инициализации системы
let systemInitialized = false;
let savedAnswersCollection: Collection | null = null;

// Инициализация коллекции сохраненных ответов
async function initSavedAnswersCollection() {
  if (!savedAnswersCollection) {
    const client = new ChromaClient({ path: "http://localhost:8000" });
    const embeddingFunction = new BGEM3EmbeddingFunction();
    
    savedAnswersCollection = await client.getOrCreateCollection({
      name: "saved_answers",
      embeddingFunction: embeddingFunction
    });
    console.log("✅ Коллекция saved_answers инициализирована");
  }
  return savedAnswersCollection;
}

// Сохранение понравившегося ответа
export async function saveAnswer(question: string, answer: string) {
  const collection = await initSavedAnswersCollection();
  const timestamp = Date.now();
  
  await collection.add({
    ids: [`answer_${timestamp}`],
    documents: [question], // Храним вопрос как документ для поиска
    metadatas: [{ 
      answer: answer,
      timestamp: timestamp,
      liked: true 
    }]
  });
  
  console.log(`💾 Сохранен ответ для вопроса: "${question}"`);
}

// Поиск исправления для похожего вопроса
async function findCorrection(question: string): Promise<{improved_answer: string, original_answer: string} | null> {
  try {
    const client = new ChromaClient({ path: "http://localhost:8000" });
    const embeddingFunction = new BGEM3EmbeddingFunction();
    
    const correctionsCollection = await client.getOrCreateCollection({
      name: "user_corrections",
      embeddingFunction: embeddingFunction
    });
    
    const results = await correctionsCollection.query({
      queryTexts: [question],
      nResults: 1,
      include: ["metadatas", "distances"]
    });
    
    if (results.metadatas && results.metadatas[0] && results.metadatas[0][0]) {
      const distance = results.distances?.[0]?.[0];
      // Если distance < 0.25, считаем вопросы очень похожими для исправления
      if (distance !== undefined && distance !== null && distance < 0.25) {
        const metadata = results.metadatas[0][0] as any;
        console.log(`🔧 Найдено исправление для похожего вопроса (distance: ${distance.toFixed(3)})`);
        return {
          improved_answer: metadata.improved_answer,
          original_answer: metadata.original_answer
        };
      }
    }
  } catch (error) {
    console.error("Ошибка при поиске исправления:", error);
  }
  
  return null;
}

// Поиск похожего сохраненного ответа
async function findSavedAnswer(question: string): Promise<string | null> {
  try {
    const collection = await initSavedAnswersCollection();
    
    const results = await collection.query({
      queryTexts: [question],
      nResults: 1,
      include: ["metadatas", "distances"]
    });
    
    if (results.metadatas && results.metadatas[0] && results.metadatas[0][0]) {
      const distance = results.distances?.[0]?.[0];
      // Если distance < 0.3, считаем вопросы похожими (можно настроить порог)
      if (distance !== undefined && distance !== null && distance < 0.3) {
        const savedAnswer = results.metadatas[0][0].answer as string;
        console.log(`✅ Найден сохраненный ответ (distance: ${distance.toFixed(3)})`);
        return savedAnswer;
      }
    }
  } catch (error) {
    console.error("Ошибка при поиске сохраненного ответа:", error);
  }
  
  return null;
}

// Экспортируем для API
export async function analyzeData(question: string): Promise<string> {
  // Если система не инициализирована, инициализируем
  if (!systemInitialized) {
    await initializeSystem();
    systemInitialized = true;
  }
  return await professionalAnalyzeData(question);
}

// Функция для улучшения и форматирования пользовательского ответа
async function improveUserAnswer(question: string, originalAnswer: string, userInput: string): Promise<string> {
  console.log(`🤖 Анализируем и улучшаем ответ пользователя...`);
  
  const userInputLower = userInput.toLowerCase();
  
  // Определяем тип обратной связи
  const isDополнение = userInputLower.includes('дополнение') || 
                      userInputLower.includes('к дополнению') ||
                      userInputLower.includes('дополнением') ||
                      userInputLower.includes('также') ||
                      userInputLower.includes('еще') ||
                      userInputLower.includes('можно добавить') ||
                      userInputLower.includes('дополнить') ||
                      userInputLower.includes('плюс') ||
                      userInputLower.includes('добавить') ||
                      userInputLower.includes('добавлю') ||
                      userInputLower.includes('дополню') ||
                      userInputLower.startsWith('к дополнению');

  // Очищаем исходный ответ от мета-информации
  const cleanOriginalAnswer = originalAnswer
    .replace(/\(Страница: [^)]+\)/gi, '')
    .replace(/---[\s\S]*/gi, '')
    .replace(/\n---\n[\s\S]*/gi, '')
    .trim();

  let improvedAnswer;

  if (isDополнение) {
    console.log(`➕ Обнаружено ДОПОЛНЕНИЕ - объединяем с исходным ответом`);
    
    // Очищаем дополнение от неформальных фраз
    let cleanAddition = userInput
      .replace(/это можно сказать дополнение к твоему ответу/gi, '')
      .replace(/к дополнению,?\s*/gi, '')
      .replace(/можно дополнить/gi, '')
      .replace(/также можно/gi, '')
      .replace(/еще можно/gi, '')
      .replace(/твой ответ/gi, '')
      .replace(/дополнение к ответу/gi, '')
      .replace(/дополнение/gi, '')
      .replace(/^[,.\s]+/g, '') // Убираем знаки препинания в начале
      .replace(/\s+/g, ' ')
      .trim();
    
    // Делаем первую букву заглавной
    if (cleanAddition) {
      cleanAddition = cleanAddition.charAt(0).toUpperCase() + cleanAddition.slice(1);
    }
    
    improvedAnswer = `${cleanOriginalAnswer}\n\n${cleanAddition}`;
    console.log(`✅ ДОПОЛНЕНИЕ: Объединили исходный ответ с дополнением пользователя`);
    
  } else {
    console.log(`� Обнаружено ИСПРАВЛЕНИЕ - заменяем ответ`);
    
    // Очищаем исправление от неформальных выражений
    improvedAnswer = userInput
      .replace(/на самом деле/gi, '')
      .replace(/правильно будет/gi, '')
      .replace(/нет, /gi, '')
      .replace(/неправильно,/gi, '')
      .replace(/\s+/g, ' ')
      .trim();
    
    // Делаем первую букву заглавной
    if (improvedAnswer) {
      improvedAnswer = improvedAnswer.charAt(0).toUpperCase() + improvedAnswer.slice(1);
    }
    
    console.log(`✅ ИСПРАВЛЕНИЕ: Заменили ответ на исправление пользователя`);
  }
  
  // Финальная очистка и форматирование
  improvedAnswer = improvedAnswer
    .replace(/\n{3,}/g, '\n\n')
    .replace(/\s+\./g, '.')
    .replace(/\s+,/g, ',')
    .trim();
  
  console.log(`📝 Исходный ответ ИИ: ${originalAnswer.substring(0, 80)}...`);
  console.log(`🎯 Ввод пользователя: ${userInput.substring(0, 80)}...`);
  console.log(`✨ Итоговый ответ: ${improvedAnswer.substring(0, 80)}...`);
  
  return improvedAnswer;
}

export async function upgradeDatabaseUsingFeedback(question: string, originalAnswer: string, userInput: string): Promise<void> {
  console.log(`🛠 Обработка обратной связи для вопроса: "${question}"`);
  
  try {
    // Улучшаем и форматируем ответ пользователя
    const improvedAnswer = await improveUserAnswer(question, originalAnswer, userInput);
    
    const client = new ChromaClient({ path: "http://localhost:8000" });
    const embeddingFunction = new BGEM3EmbeddingFunction();
    
    // Создаем или получаем коллекцию для сохранения исправлений
    const correctionsCollection = await client.getOrCreateCollection({
      name: "user_corrections",
      embeddingFunction: embeddingFunction,
      metadata: {
        description: "Коллекция пользовательских исправлений неверных ответов ИИ"
      }
    });
    
    const timestamp = Date.now();
    
    // Сохраняем исправление с улучшенным ответом
    await correctionsCollection.add({
      ids: [`correction_${timestamp}`],
      documents: [question], // Вопрос как документ для поиска
      metadatas: [{
        question: question,
        original_answer: originalAnswer,
        improved_answer: improvedAnswer, // Используем улучшенный ответ
        original_user_input: userInput, // Сохраняем оригинал для истории
        timestamp: timestamp,
        created_at: new Date().toISOString()
      }]
    });
    
    console.log(`✅ Сохранено исправление: вопрос "${question}"`);
    console.log(`📤 Исходный ответ ИИ: ${originalAnswer.substring(0, 100)}...`);
    console.log(`📝 Ввод пользователя: ${userInput.substring(0, 100)}...`);
    console.log(`✨ Улучшенный ответ: ${improvedAnswer.substring(0, 100)}...`);
    
    // Также сохраняем улучшенный ответ в коллекцию понравившихся ответов
    await saveAnswer(question, improvedAnswer);
    console.log(`💾 Улучшенный ответ сохранен в коллекцию понравившихся ответов`);
    
  } catch (error) {
    console.error("❌ Ошибка при сохранении исправления:", error);
    throw error;
  }
}

// Главная функция для демонстрации профессиональной работы
export async function init() {
  try {
    // Проверяем аргументы командной строки для принудительной перезагрузки
    const forceReload = process.argv.includes('--force-reload') || process.argv.includes('-f');
    if (forceReload) {
      console.log("🔄 Принудительная перезагрузка векторной базы данных...");
    }
    
    // Инициализируем систему
    await initializeSystem(forceReload);
    
  } catch (error) {
    console.error("💥 Критическая ошибка:", error);
  }
}

// Запускаем профессиональную систему
if (import.meta.url === `file://${process.argv[1]}`) {
  init().catch(console.error);
}