import TopBar from "../components/TopBar.jsx";

const TERMS = [
  {
    name: "统计显著性",
    baike: "统计显著性",
    text: "p 值小于阈值时，我们说结果在统计上显著；它只描述“在原假设下出现当前结果的概率”，不说明效应大小或实际重要性。",
  },
  {
    name: "P 值",
    baike: "P值",
    text: "在原假设成立时，观察到当前或更极端结果的概率；它不是“原假设为真的概率”。",
  },
  {
    name: "效应量",
    baike: "效应量",
    text: "衡量差异或关联有多大，不会被样本量直接放大；显著但效应量小，结论的实际意义有限。",
  },
  {
    name: "置信区间",
    baike: "置信区间",
    text: "估计值的不确定性范围；区间的位置和宽度一起告诉我们，这句话能说到哪。",
  },
];

function baikeUrl(query) {
  return `https://baike.baidu.com/search/word?word=${encodeURIComponent(query)}`;
}

export default function GlossaryPage() {
  return (
    <>
      <TopBar backTo="/" backLabel="返回首页" />
      <main className="container subpage-main">
        <div className="subpage-head">
          <p className="kicker">Glossary · 站内优先</p>
          <h1>站内术语页</h1>
          <p className="subpage-lede">
            讲解框里带虚线下划线的词，最终都会落到这里。先给一句人话，再给严格定义；外部百科只作为延伸阅读。
          </p>
        </div>
        <div className="subpage-grid">
          {TERMS.map((term) => (
            <article className="subpage-card" key={term.name}>
              <h2>{term.name}</h2>
              <p>{term.text}</p>
              <div className="term-links">
                <span>延伸阅读</span>
                <a
                  className="term-link"
                  href={baikeUrl(term.baike)}
                  target="_blank"
                  rel="noopener noreferrer"
                >
                  百度百科 ↗
                </a>
              </div>
            </article>
          ))}
        </div>
        <p className="subpage-note">
          外部链接会新开标签页；百科内容仅作延伸阅读，统计口径以本页与契约为准。
        </p>
      </main>
    </>
  );
}
