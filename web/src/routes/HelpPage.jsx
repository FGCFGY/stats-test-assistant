import TopBar from "../components/TopBar.jsx";

const STEPS = [
  {
    step: "01",
    title: "选数据",
    text: "上传 CSV，或从首页「教学示例数据」里挑一份；先看文件名和行列数。",
  },
  {
    step: "02",
    title: "确认口径",
    text: "目标、正类、类型、去重、哨兵；口径一变，样本就变，结论不能沿用。",
  },
  {
    step: "03",
    title: "选意图",
    text: "比较、关系、比例、质量；系统会匹配方法并检查前提。",
  },
  {
    step: "04",
    title: "看结论",
    text: "效应量、置信区间、前提和边界一起看；再用探索性检验看结论有多稳。",
  },
];

export default function HelpPage() {
  return (
    <>
      <TopBar backTo="/" backLabel="返回首页" />
      <main className="container subpage-main">
        <div className="subpage-head">
          <p className="kicker">Help</p>
          <h1>使用帮助</h1>
          <p className="subpage-lede">第一次用，按这四步走；每一步都有讲解，不用先背统计。</p>
        </div>
        <div className="help-grid">
          {STEPS.map((item) => (
            <article className="help-step" key={item.step}>
              <span className="step">{item.step}</span>
              <h2>{item.title}</h2>
              <p>{item.text}</p>
            </article>
          ))}
        </div>
        <div className="help-faq">
          <h2>常见问题</h2>
          <p>
            <b>没有数据怎么办？</b>先用教学示例数据走一遍。
          </p>
          <p>
            <b>显著就说明结论可靠吗？</b>不；还要看效应量、区间、前提和稳健性。
          </p>
          <p>
            <b>为什么有的分析被阻断？</b>数据或前提不满足时，系统不会硬算。
          </p>
        </div>
        <p className="subpage-note">设计示意：使用帮助页为静态内容，后续可补充图文与演示。</p>
      </main>
    </>
  );
}
