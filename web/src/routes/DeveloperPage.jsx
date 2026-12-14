import TopBar from "../components/TopBar.jsx";

export default function DeveloperPage() {
  return (
    <>
      <TopBar backTo="/" backLabel="返回首页" />
      <main className="container subpage-main">
        <div className="subpage-head">
          <p className="kicker">Developer</p>
          <h1>开发者信息</h1>
          <p className="subpage-lede">
            一个统计专业研究生，把统计检验里最容易踩的坑，做成一套能讲清楚的工具。
          </p>
        </div>
        <div className="developer-card">
          <div className="developer-avatar">统</div>
          <div>
            <h2>统计专业研究生 · 独立开发</h2>
            <p>2026 TRAE AI 创造力大赛 · 学习科研赛道</p>
          </div>
        </div>
        <div className="developer-grid">
          <div>
            <b>项目</b>
            <p>统计慢镜头：面向二分类截面数据的可信统计检验与讲解工具。</p>
          </div>
          <div>
            <b>技术</b>
            <p>确定性统计引擎 + 6 类结果块 + 证据包 + 站内讲解层。</p>
          </div>
          <div>
            <b>联系</b>
            <p>比赛期间通过 TRAE 社区联系；正式版会补充项目主页。</p>
          </div>
        </div>
        <p className="subpage-note">设计示意：开发者页为静态占位，正式版会补充头像、主页与联系方式。</p>
      </main>
    </>
  );
}
