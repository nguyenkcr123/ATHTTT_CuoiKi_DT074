class Demo {
 void doPost(Request request, Response response) throws Exception {
  String x=request.getParameter("x");
  response.getWriter().println(encoder.encodeForHTML(x));
 }
}
